"""Background (django-rq) jobs that stitch together the helper modules."""

import os
from time import sleep

from django.core.files.base import ContentFile
from django_rq import job
from pdfminer.high_level import extract_text

from ..models import Course, Lecture
from .aws import generate_presigned_url, get_temp_file_from_s3
from .pdf_processing import create_embeddings, extract_text_from_pdf, process_full_pdf
from .quiz import create_quiz_gpt4, get_final_quiz, get_quiz_from_lecture_slides, quiz_api_call
from .study_plan import chunk_text, get_final_plan, iterative_api_calls, save_text_to_pdf


@job
def process_pdf_background(lecture_id, course_id):
    course = Course.objects.get(id=course_id)
    lecture = Lecture.objects.get(id=lecture_id)

    # Handle transcript if exists
    if lecture.lecture_transcript:
        transcript_url = generate_presigned_url('lectureme', lecture.lecture_transcript.name)
        transcript_tmp_path = get_temp_file_from_s3(transcript_url)
        t_text = extract_text(transcript_tmp_path)
        lecture.transcript_text = t_text
        os.remove(transcript_tmp_path)

    # Process PDF
    pdf_url = generate_presigned_url('lectureme', lecture.lecture_pdf.name)
    pdf_tmp_path = get_temp_file_from_s3(pdf_url)

    # Get PDF text and create embeddings
    text_as_list = process_full_pdf(pdf_tmp_path, lecture.name, course)
    text = "\n".join(text_as_list)
    if lecture.transcript_text:
        text = text + lecture.transcript_text
    lecture.lecture_text = text
    lecture.embeddings = create_embeddings(text)

    # Save slides text
    json_dict = {str(index + 1): value for index, value in enumerate(text_as_list)}
    lecture.slides_text = json_dict

    # Generate and save quiz
    lecture_quiz = get_quiz_from_lecture_slides(text, lecture.name)
    lecture_quiz = str(lecture_quiz)
    pdf_quiz = save_text_to_pdf(lecture_quiz, lecture.name + "_quiz")
    lecture.practice_quiz.save(pdf_quiz.name, pdf_quiz, save=True)

    os.remove(pdf_tmp_path)
    lecture.save()


# This function creates both: Practice Quiz and Study Plan
@job
def generate_study_plan_and_quiz(pk):
    lecture = Lecture.objects.get(id=pk)

    slides_url = generate_presigned_url('lectureme', lecture.lecture_pdf.name)
    slides_tmp_path = get_temp_file_from_s3(slides_url)
    slides = extract_text_from_pdf(slides_tmp_path)
    os.remove(slides_tmp_path)

    transcript_url = generate_presigned_url('lectureme', lecture.lecture_transcript.name)
    transcript_tmp_path = get_temp_file_from_s3(transcript_url)
    transcript = extract_text_from_pdf(transcript_tmp_path)
    os.remove(transcript_tmp_path)

    slides_chunks = chunk_text(slides)
    transcript_chunks_for_quiz = chunk_text(transcript, max_tokens=7500)
    transcript_chunks = chunk_text(transcript)

    # Used GPT 4 for transcript because it was more accurate
    slides_quiz = quiz_api_call(slides_chunks, lecture.name)
    transcript_quiz = create_quiz_gpt4(transcript_chunks_for_quiz, lecture.name)

    slides_study_plan = iterative_api_calls(slides_chunks, lecture.name)
    transcript_study_plan = iterative_api_calls(transcript_chunks, lecture.name)

    combined_quiz = "Quiz from slides: \n" + slides_quiz + "\n Quiz from transcript: \n" + transcript_quiz
    combined_study_plan = "Study plan from slides \n" + slides_study_plan + "\n Study plan from transcript" + transcript_study_plan
    sleep(70)
    final_study_plan = get_final_plan(combined_study_plan, lecture.name)
    sleep(70)
    the_quiz = get_final_quiz(combined_quiz, lecture.name)

    study_plan = save_text_to_pdf(final_study_plan, f"study_plan_{pk}.pdf")
    quiz = save_text_to_pdf(the_quiz, f"practice_quiz_{pk}.pdf")

    lecture.studyplan.save(f"study_plan_{pk}.pdf", ContentFile(study_plan.getvalue()))
    lecture.practice_quiz.save(f"practice_quiz_{pk}.pdf", ContentFile(quiz.getvalue()))

    lecture.save()
