"""Lecture CRUD, the lecture listing/content pages and PDF viewers."""

import json
import os
from time import sleep
from urllib.parse import quote

import django_rq
import openai
from django.contrib.auth.decorators import login_required
from django.db.models import Case, When
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST
from pdfminer.high_level import extract_text

from ..forms import AddLecture, EditLecture
from ..models import Course, Lecture, Message, Slide_Messages
from .aws import generate_presigned_url, get_temp_file_from_s3
from .pdf_processing import create_embeddings
from .tasks import process_pdf_background


# Lectures
@login_required(login_url='login')
def lecturepage(request, pk):
    courses = Course.objects.get(id=pk)
    lectures = Lecture.objects.filter(course=courses)

    if courses.created_by == request.user or request.user.is_superuser:
        lectures = Lecture.objects.filter(course=courses)
    elif request.user in courses.enrolled.all():
        lectures = Lecture.objects.filter(course=courses)
    else:
        raise Http404("Course not found")

    # Ordering the lectures
    lectures = lectures.annotate(
        custom_order=Case(
            When(syllabus=True, then=0),  # Syllabus comes first
            default=1
        )
    ).order_by('custom_order', '-date')  # Newest lectures on top

    context = {'courses': courses, 'lectures': lectures}
    return render(request, 'lecturepage.html', context)


@login_required(login_url='login')
def addLecture(request, pk):
    course = get_object_or_404(Course, id=pk)
    if request.user != course.created_by:
        raise Http404("You are not allowed to add this lecture")
    form = AddLecture()
    if request.method == 'POST':
        form = AddLecture(request.POST, request.FILES)
        if form.is_valid():
            lecture = form.save(commit=False)
            lecture.course = course
            lecture.save()

            # Instead of processing immediately, queue the job
            if not lecture.syllabus:
                lecture_name = lecture.name
                pdf_url = generate_presigned_url('lectureme', lecture.lecture_pdf.name)

                # Queue the processing job
                django_rq.enqueue(process_pdf_background,
                                lecture.id,
                                course.id,
                                job_timeout='1h')  # Set appropriate timeout

                return redirect('lecturepage', pk=pk)

            # If there's a syllabus, just process the PDF for text extraction
            else:
                pdf_url = generate_presigned_url('lectureme', lecture.lecture_pdf.name)
                pdf_tmp_path = get_temp_file_from_s3(pdf_url)
                text = extract_text(pdf_tmp_path)
                lecture.lecture_text = text
                lecture.embeddings = create_embeddings(text)
                os.remove(pdf_tmp_path)
                lecture.save()

            return redirect('lecturepage', pk=pk)
    context = {'form': form}
    return render(request, 'add_lecture.html', context)


@login_required(login_url='login')
def deleteLecture(request, pk):
    lecture = Lecture.objects.get(id=pk)
    course = lecture.course
    if request.user != course.created_by:
        raise Http404("You are not allowed to delete this lecture")
    if request.method == 'POST':
        lecture.delete()
        return redirect('lecturepage', pk=lecture.course.id)
    context = {'lecture': lecture, 'obj': lecture}
    return render(request, 'delete.html', context)


def cleanTranscript(transcript_chunks, lecture_name):
    last_response = ""
    all_responses = []

    for chunk in transcript_chunks:
        conversation = [
            {"role": "user", "content": f'You are given a lecture transcript for {lecture_name}. Your task is to clean it, remove noise, check for spelling errors, and ensure you do not remove anything important. "{chunk}"'},
        ]

        if last_response:
            conversation.append({"role": "user", "content": f'Your last cleaned chunk for the same transcript was: {last_response}'})
            sleep(70)

        response = openai.ChatCompletion.create(model='gpt-4o', messages=conversation)
        last_response = response['choices'][0]['message']['content']
        all_responses.append(last_response)

    return ''.join(all_responses)


def editLecture(request, pk):
    lecture = Lecture.objects.get(id=pk)
    course = lecture.course

    if request.user != course.created_by:
        raise Http404("You are not allowed to edit this lecture")

    form = EditLecture(instance=lecture)

    if request.method == 'POST':
        form = EditLecture(request.POST, request.FILES, instance=lecture)
        if form.is_valid():
            # Check if lecture text is changed
            if 'lecture_text' in form.changed_data:
                # Save the form first to update the lecture object
                updated_lecture = form.save()
                # Generate new embeddings
                updated_lecture.embeddings = create_embeddings(updated_lecture.lecture_text)
                updated_lecture.save()

            else:
                form.save()

            return redirect('lecturepage', pk=course.id)

    context = {'form': form}
    return render(request, 'add_lecture.html', context)  # Assuming you have a separate template for editing


# lecture page (with tabs)
@login_required(login_url='login')
def view_lecture_content(request, pk):
    lecture = Lecture.objects.get(id=pk)
    messages = Message.objects.filter(lecture=lecture, user=request.user, is_deleted=False).order_by('-timestamp')[:50][::-1]
    slide_messages = Slide_Messages.objects.filter(lecture=lecture, user=request.user, is_deleted=False).order_by('-timestamp')[:50][::-1]
    study_plan_path = generate_presigned_url('lectureme', lecture.studyplan.name)
    study_plan_path_encoded = quote(study_plan_path, safe='')  # URL encode the entire S3 pre-signed URL
    practice_quiz_path = generate_presigned_url('lectureme', lecture.practice_quiz.name)
    practice_quiz_path_encoded = quote(practice_quiz_path, safe='')  # URL encode the entire S3 pre-signed URL
    slides_path = generate_presigned_url('lectureme', lecture.lecture_pdf.name)
    slides_path_encoded = quote(slides_path, safe='')  # URL encode the entire S3 pre-signed URL

    context = {
        'lecture': lecture,
        'messages': messages,
        'study_plan': study_plan_path_encoded,
        'practice_quiz': practice_quiz_path_encoded,
        'slides': slides_path_encoded,
        'slide_messages': slide_messages
    }
    return render(request, 'lecture.html', context)


# View PDF in pdf.js
@login_required(login_url='login')
def view_study_plan(request, pk):
    lecture = Lecture.objects.get(id=pk)
    study_plan_path = generate_presigned_url('lectureme', lecture.studyplan.name)
    study_plan_path_encoded = quote(study_plan_path, safe='')  # URL encode the entire S3 pre-signed URL
    context = {'study_plan_path': study_plan_path_encoded, 'lecture': lecture}
    return render(request, 'studyplan_pdf.html', context)


@login_required(login_url='login')
def view_practice_quiz(request, pk):
    lecture = Lecture.objects.get(id=pk)
    practice_quiz_path = generate_presigned_url('lectureme', lecture.practice_quiz.name)
    practice_quiz_path_encoded = quote(practice_quiz_path, safe='')  # URL encode the entire S3 pre-signed URL
    context = {'practice_quiz_path': practice_quiz_path_encoded, 'lecture': lecture}
    return render(request, 'practicequiz_pdf.html', context)


@login_required(login_url='login')
def view_slides(request, pk):
    lecture = Lecture.objects.get(id=pk)
    slides_path = generate_presigned_url('lectureme', lecture.lecture_pdf.name)
    slides_path_encoded = quote(slides_path, safe='')  # URL encode the entire S3 pre-signed URL
    context = {'slides_path': slides_path_encoded, 'lecture': lecture}
    return render(request, 'slides_pdf.html', context)


@require_POST
def update_page_number(request):
    data = json.loads(request.body)
    page_number = data.get('page')
    # Process the page number as needed

    return JsonResponse({'status': 'success'})
