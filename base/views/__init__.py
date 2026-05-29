"""Backwards-compatible ``views`` package.

The original ``base/views.py`` grew to ~1300 lines mixing request handlers,
OpenAI/LangChain helpers, PDF processing, AWS access and background jobs in a
single module. It has been split into focused submodules:

* ``config``         - shared clients, constants and SDK configuration
* ``aws``            - S3 helpers + ``get_s3_url`` / ``pdf_proxy`` views
* ``pdf_processing`` - PDF reading, vision OCR, embeddings, text extraction
* ``study_plan``     - token accounting, chunking, study-plan generation
* ``quiz``           - practice-quiz generation
* ``tasks``          - django-rq background jobs
* ``auth``           - static pages, authentication, account management
* ``courses``        - course CRUD + enrollment
* ``lectures``       - lecture CRUD, listing pages, PDF viewers
* ``chat``           - LLM tutor chat views

Every public name that previously lived in ``base.views`` is re-exported here,
so ``from . import views`` / ``views.<name>`` keeps working unchanged.
"""

from .aws import (
    generate_presigned_url,
    get_pdf_from_s3,
    get_s3_url,
    get_temp_file_from_s3,
    pdf_proxy,
)
from .auth import (
    about,
    delete_account,
    enroll_in_courses,
    home,
    loginPage,
    logoutUser,
    my_account,
    signUp,
)
from .chat import (
    chat,
    chatbot,
    chatbot_second,
    clear_conversation,
    create_and_return_message,
    get_previous_messages,
    slides_chatbot,
)
from .courses import (
    coursepage,
    createCourse,
    deleteCourse,
    enroll_student_view,
    enroll_students,
    updateCourse,
    viewEnrollment,
)
from .lectures import (
    addLecture,
    cleanTranscript,
    deleteLecture,
    editLecture,
    lecturepage,
    update_page_number,
    view_lecture_content,
    view_practice_quiz,
    view_slides,
    view_study_plan,
)
from .pdf_processing import (
    create_embeddings,
    encode_image,
    extract_text_from_pdf,
    find_document_pages,
    get_first_two_numbers,
    get_total_pages,
    process_full_pdf,
    process_pdf,
)
from .quiz import (
    create_quiz_gpt4,
    get_final_quiz,
    get_quiz_from_lecture_slides,
    quiz_api_call,
)
from .study_plan import (
    chunk_text,
    get_final_plan,
    get_tokens,
    iterative_api_calls,
    save_text_to_pdf,
)
from .tasks import generate_study_plan_and_quiz, process_pdf_background

__all__ = [
    # aws
    'generate_presigned_url', 'get_pdf_from_s3', 'get_s3_url', 'get_temp_file_from_s3', 'pdf_proxy',
    # auth
    'about', 'delete_account', 'enroll_in_courses', 'home', 'loginPage', 'logoutUser',
    'my_account', 'signUp',
    # chat
    'chat', 'chatbot', 'chatbot_second', 'clear_conversation', 'create_and_return_message',
    'get_previous_messages', 'slides_chatbot',
    # courses
    'coursepage', 'createCourse', 'deleteCourse', 'enroll_student_view', 'enroll_students',
    'updateCourse', 'viewEnrollment',
    # lectures
    'addLecture', 'cleanTranscript', 'deleteLecture', 'editLecture', 'lecturepage',
    'update_page_number', 'view_lecture_content', 'view_practice_quiz', 'view_slides',
    'view_study_plan',
    # pdf_processing
    'create_embeddings', 'encode_image', 'extract_text_from_pdf', 'find_document_pages',
    'get_first_two_numbers', 'get_total_pages', 'process_full_pdf', 'process_pdf',
    # quiz
    'create_quiz_gpt4', 'get_final_quiz', 'get_quiz_from_lecture_slides', 'quiz_api_call',
    # study_plan
    'chunk_text', 'get_final_plan', 'get_tokens', 'iterative_api_calls', 'save_text_to_pdf',
    # tasks
    'generate_study_plan_and_quiz', 'process_pdf_background',
]
