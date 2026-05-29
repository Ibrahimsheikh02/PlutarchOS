"""PDF reading, OCR-via-vision, text extraction and embedding helpers."""

import base64
import io
import pickle

import openai
import PyPDF2
from django_rq import job
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from pdf2image import convert_from_path
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTTextBox, LTTextLine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import openai_api_key


def create_embeddings(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    embeddings = OpenAIEmbeddings(openai_api_key=openai_api_key,
                                  model="text-embedding-ada-002")
    VectorStore = FAISS.from_texts(chunks, embeddings)

    return pickle.dumps(VectorStore)


# GPT 4 VISION READING TEXT
def encode_image(image, max_size_mb=20, quality=85):
    # Convert to JPEG for consistency
    image_buffer = io.BytesIO()
    image.save(image_buffer, format='JPEG', quality=quality)
    image_buffer.seek(0)
    encoded_image = base64.b64encode(image_buffer.getvalue()).decode('utf-8')

    # Check size
    if len(encoded_image) / 1e6 > max_size_mb:
        if quality > 10:  # Prevent quality from going too low
            return encode_image(image, max_size_mb, quality - 10)
        else:
            raise ValueError("Unable to compress image below 20 MB")

    return encoded_image


def process_pdf(pdf_path, page_number, lecture_name, course):
    # Note: Now processing a single page at a time
    image = convert_from_path(pdf_path, first_page=page_number, last_page=page_number)[0]
    base64_image = encode_image(image)

    messages = [{
        "role": "user",
        "content": [{
            "type": "text",
            "text":
f"""
You are a visual PDF reader. You are given part of a \
lecture titled {lecture_name} in a course titled {course.name}. \
Your job is to read the slide by returning everything RELEVANT written on the slide and \
explaining the illustration if there is one on the side.
Try to be very detailed as students will use this to understand the lecture. \
"""
        }, {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}",
                "detail": "auto"
            }
        }]
    }]

    response = openai.ChatCompletion.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=4000
    )
    return response.choices[0].message.content


def get_total_pages(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        return len(reader.pages)


@job
def process_full_pdf(pdf_path, lecture_name, course):
    total_pages = get_total_pages(pdf_path)
    responses = []
    for page_number in range(1, total_pages + 1):
        print(f"PAGE NUMBER: {page_number}")
        response = process_pdf(pdf_path, page_number, lecture_name, course)
        responses.append(response)
    return responses


def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page_num in range(len(reader.pages)):
            text += reader.pages[page_num].extract_text()
    return text


# Finding relevant pages
def find_document_pages(pdf_stream, documents):
    # Step 1: Extract pages from the PDF
    pdf_pages = []
    for page_layout in extract_pages(pdf_stream):
        page_text = ''
        for element in page_layout:
            if isinstance(element, (LTTextBox, LTTextLine)):
                page_text += element.get_text()
        pdf_pages.append(page_text)

    vectorizer = TfidfVectorizer().fit([doc.page_content for doc in documents] + pdf_pages)

    page_results = []

    # Step 2: Compare each document to each page
    for doc in documents:
        doc_vector = vectorizer.transform([doc.page_content])
        pages_found = []

        for i, page_text in enumerate(pdf_pages):
            page_vector = vectorizer.transform([page_text])
            similarity = cosine_similarity(doc_vector, page_vector)

            # Step 3: Check if similarity is above the threshold
            if similarity[0][0] >= 0.5:
                pages_found.append(str(i + 1))  # +1 because pages typically start from 1, not 0.

        page_results.append(','.join(pages_found))

    page_results = get_first_two_numbers(page_results)

    return page_results


def get_first_two_numbers(data_list):
    result = []

    for sublist in data_list:
        nums = sorted([int(num) for num in sublist.split(',') if num.strip()])
        result.extend(nums[:2])

    # Remove duplicates and sort
    unique_sorted_result = sorted(set(result))

    # Convert to string
    return ', '.join(map(str, unique_sorted_result))
