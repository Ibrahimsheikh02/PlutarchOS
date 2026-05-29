"""Practice-quiz generation helpers."""

from time import sleep

import openai
from django_rq import job


def quiz_api_call(chunks, lecture_name):
    last_response = ''
    all_responses = []
    for chunk in chunks:
        conversation = [{'role': 'user', 'content': f'You are given lecture material for {lecture_name} which is either lecture slides or lecture transcript. \
                    Your task is to create a practice six questions multiple choice quiz with 4 options of which 1 is correct for each question for students\
                          based on the material provided. If you are unable to create at least 3 questions, please respond with "I cannot complete the task". The lecture material is:\n {chunk}'}]
        if last_response:
            conversation.append({"role": "user", "content": f'Your last practice quiz was: {last_response}'})
            sleep(70)
        response = openai.ChatCompletion.create(model='gpt-3.5-turbo-16k', messages=conversation)
        last_response = response['choices'][0]['message']['content']
        all_responses.append(last_response)

    final_response = " ".join(all_responses)
    return final_response


def create_quiz_gpt4(chunks, lecture_name):
    last_response = ''
    all_responses = []
    for chunk in chunks:
        conversation = [{'role': 'user', 'content': f'You are given part of the lecture transcript for {lecture_name}. \
                    Your task is to create a practice six questions multiple choice quiz with 4 options of which 1 is correct for each question for students\
                    based on the material provided. If this is a successive call, then your previous quiz will be provided after the transcript. The lecture material is:\n {chunk}'}]
        if last_response:
            conversation.append({"role": "user", "content": f'Your last practice quiz was: {last_response}'})
            sleep(70)
        response = openai.ChatCompletion.create(model='gpt-4', messages=conversation)
        last_response = response['choices'][0]['message']['content']
        all_responses.append(last_response)

    final_response = " ".join(all_responses)
    return final_response


def get_final_quiz(combined_quiz, lecture_name):
    conversation = [
        {'role': 'user', 'content': f'You were given the task to create a quiz using lecture slides for {lecture_name} and \
                    a quiz using lecture transcript for {lecture_name}. Your job now is to concatenate the quizzes and return A QUIZ with as many \
                    questions as you can and to ensure \
                    there is no repetition. Also try to ensure the quiz covers a range of topics. Format the quiz so that there is a question,\
                    then its four options (each its own line) then the next question and so on. The questions and answers should be left-formatted.\
                    The title should be Practice Quiz for {lecture_name} in the center and on a new page below it, list all the answers in order.\
                    Give the quiz in html formatted text. Be careful and do not make mistakes. At the end, write: "This quiz was generated using \
                    artificial intelligence, lecture transcript, and slides. It is prone to errors so please be careful and review it carefully.  \
                    Do not write anything else\
                    Quiz:\n {combined_quiz}'}
    ]
    response = openai.ChatCompletion.create(model='gpt-4', messages=conversation)
    quiz = response['choices'][0]['message']['content']
    return quiz


@job
def get_quiz_from_lecture_slides(slides_text, lecture_name):
    conversation = [{'role': 'user', 'content': f"""


You are given the description of the lecture slides for {lecture_name}. \
Your task is to create a 10 questions multiple choice quiz \
with 4 options of where 1 is correct for each question \
based on the material provided. The difficulty should be high as these are college students. \
Return an html format quiz which can be automatically converted to a PDF.
The title should be Quiz for {lecture_name}
Please format the questions like this where the answers are at the end of the document.
1) What's 2 + 2?
a) 3
b) 4
c) 5
d) 6
2) What's 3 + 3
a) 1
b) 3
c) 6
d) 10

Correct Responses
1) b
2) c

etc.
 The lecture material is:\n {slides_text}
"""}]
    response = openai.ChatCompletion.create(model='gpt-4-1106-preview', messages=conversation)
    response = response['choices'][0]['message']['content']

    return response
