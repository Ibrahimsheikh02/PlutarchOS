"""Shared configuration, third-party clients and module-level constants.

This module centralises the side effects that used to live at the top of the
original monolithic ``views.py`` (configuring the OpenAI SDK, creating the
boto3 S3 client and reading environment variables) so the rest of the package
can import them without duplicating the setup.
"""

import os

import boto3
import openai
from django.conf import settings

# Runtime environment ("local" or "production").
DJANGO_ENV = os.environ.get('DJANGO_ENV', 'local')

# OpenAI configuration.
openai.api_key = settings.OPENAI_API_KEY
openai_api_key = settings.OPENAI_API_KEY
openai_chat_model = "gpt-4o"

# Default model used by the study-plan / quiz token helpers.
model = 'gpt-4o'

# AWS configuration.
AWS_ACCESS_KEY_ID = os.environ.get('AWS_ACCESS_KEY_ID')
AWS_SECRET_ACCESS_KEY = os.environ.get('AWS_SECRET_ACCESS_KEY')
s3 = boto3.client('s3')
