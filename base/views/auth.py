"""Static pages, authentication and account-management views."""

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import PasswordChangeForm
from django.contrib.auth.models import Group
from django.shortcuts import redirect, render

from ..forms import CustomUserCreationForm, UsernameChangeForm
from ..models import Course


# Home Page
def home(request):
    return render(request, 'homepage.html')


# About Page
def about(request):
    return render(request, 'about.html')


# Authentication
def loginPage(request):
    if request.user.is_authenticated:
        return redirect('home')

    if request.method == 'POST':
        email = request.POST.get('email').lower()  # Changed from username to email
        password = request.POST.get('password')

        # Authenticate with email
        user = authenticate(request, username=email, password=password)  # username parameter receives the email

        if user is not None:
            login(request, user)
            return redirect('coursepage')  # or any other page you'd like to redirect to
        else:
            messages.error(request, 'Email or Password is incorrect')

    context = {"page": 'login'}
    return render(request, 'login.html', context)


@login_required(login_url='login')
def logoutUser(request):
    logout(request)
    return redirect('home')


def signUp(request):
    form = CustomUserCreationForm()
    context = {"page": 'register', "form": form}

    if request.method == 'POST':
        form = CustomUserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            enroll_in_courses(user)

            # Assign user to a group, if necessary
            group = Group.objects.get(name='Student')
            group.user_set.add(user)

            messages.success(request, 'Account was created for ' + user.email)  # Changed from username to email
            login(request, user)
            return redirect('home')

        else:
            messages.error(request, 'An error has occurred during registration')

    return render(request, 'login.html', context)


def enroll_in_courses(user):
    all_courses = Course.objects.all()
    for course in all_courses:
        if course.roster:
            email_list = [email.strip().lower() for email in course.roster.split(',')]
            if user.email.lower() in email_list:
                course.enrolled.add(user)


# Change password, username, delete account
@login_required(login_url='login')
def my_account(request):
    username_form = None
    password_form = None

    if request.method == 'POST':
        if 'change_username' in request.POST:
            username_form = UsernameChangeForm(request.POST, instance=request.user)
            if username_form.is_valid():
                username_form.save()
                return redirect('home')
            else:
                password_form = PasswordChangeForm(request.user)
        elif 'change_password' in request.POST:
            password_form = PasswordChangeForm(request.user, request.POST)
            if password_form.is_valid():
                user = password_form.save()
                update_session_auth_hash(request, user)
                return redirect('home')
            else:
                username_form = UsernameChangeForm(instance=request.user)
    else:
        username_form = UsernameChangeForm(instance=request.user)
        password_form = PasswordChangeForm(request.user)

    return render(request, 'my_account.html', {'username_form': username_form, 'password_form': password_form})


@login_required(login_url='login')
def delete_account(request):
    if request.method == 'POST':
        user = request.user
        user.delete()
        messages.success(request, 'Account was deleted successfully')
        return redirect('home')
    return render(request, 'delete_account_confirm.html')
