"""AWS S3 helpers and the small views that expose them."""

import os

import boto3
import requests
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, JsonResponse

from .config import AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, s3


def get_temp_file_from_s3(url):
    s3 = boto3.client('s3', aws_access_key_id=AWS_ACCESS_KEY_ID, aws_secret_access_key=AWS_SECRET_ACCESS_KEY, region_name='us-east-2')
    bucket_name = 'lectureme'

    # Update this split to handle the URL format you provided
    key_parts = url.split('lectureme.s3.amazonaws.com/')
    if len(key_parts) != 2:
        raise ValueError(f"Unexpected URL format: {url}")

    # We need to split off the query parameters from the key
    key = key_parts[1].split('?')[0]

    tmp_file_name = os.path.join('/tmp', key.split('/')[-1])
    s3.download_file(bucket_name, key, tmp_file_name)

    return tmp_file_name


def get_pdf_from_s3(bucket_name, file_key):
    from io import BytesIO

    file_key = 'media/' + file_key
    s3_object = s3.get_object(Bucket=bucket_name, Key=file_key)
    s3_file_content = s3_object['Body'].read()
    return BytesIO(s3_file_content)


# AWS url security
def generate_presigned_url(bucket_name, object_name, expiration=3600):
    object_name = 'media/' + object_name
    s3_client = boto3.client('s3', region_name='us-east-2')
    response = s3_client.generate_presigned_url('get_object',
                                                Params={'Bucket': bucket_name,
                                                        'Key': object_name},
                                                ExpiresIn=expiration)
    return response


@login_required
def get_s3_url(request, file_key):
    if request.method == "GET":
        url = generate_presigned_url('lectureme', file_key)
        return JsonResponse({'url': url})
    return JsonResponse({'error': 'Invalid Method'}, status=400)


@login_required(login_url='login')
def pdf_proxy(request, file_name):

    file_name = file_name
    # Generate presigned S3 URL
    pdf_url = generate_presigned_url('lectureme', file_name)

    # Fetch the PDF from S3 using the pre-signed URL
    response = requests.get(pdf_url, stream=True)

    # Stream the PDF file
    return FileResponse(response.iter_content(chunk_size=8192), content_type='application/pdf')
