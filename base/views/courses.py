"""Course CRUD, enrollment management and the course listing page."""

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import Http404
from django.shortcuts import redirect, render

from ..forms import CourseForm, EnrollStudentsForm
from ..models import Course, User


# Courses (Coursepage)
@login_required(login_url='login')
def coursepage(request):

    user = request.user.email.capitalize()
    mycourses = Course.objects.all()
    is_professor = request.user.groups.filter(name='Professor').exists()
    context = {'mycourses': mycourses, 'user': user, 'is_professor': is_professor}

    return render(request, 'coursepage.html', context)


@login_required(login_url='login')
def createCourse(request):
    if request.method == 'POST':
        form = CourseForm(request.POST, request.FILES)
        if form.is_valid():
            course = form.save(commit=False)
            course.created_by = request.user
            course.save()
            form.save_m2m()
            enroll_students(course)
            return redirect('home')
    else:
        form = CourseForm()
    context = {'form': form}
    return render(request, 'create_course.html', context)


def enroll_students(course):
    if course.roster:
        email_list = course.roster.split(',')  # Split the roster into a list of emails
        for email in email_list:
            try:
                user = User.objects.get(email=email.strip())
                course.enrolled.add(user)
            except User.DoesNotExist:
                pass  # Ignore if user does not exist


@login_required(login_url='login')
def updateCourse(request, pk):
    course = Course.objects.get(id=pk)
    form = CourseForm(instance=course)

    if request.user != course.created_by:
        raise Http404("You are not allowed to edit this course")

    if request.method == 'POST':
        form = CourseForm(request.POST, instance=course)
        if form.is_valid():
            updated_course = form.save()
            enroll_students(updated_course)
            return redirect('home')

    context = {'form': form}

    return render(request, 'create_course.html', context)


@login_required(login_url='login')
def deleteCourse(request, pk):
    course = Course.objects.get(id=pk)
    if request.user != course.created_by:
        raise Http404("You are not allowed to delete this lecture")
    if request.method == 'POST':
        course.delete()
        return redirect('home')
    context = {'course': course, 'obj': course}
    return render(request, 'delete.html', context)


# Enrollment
@login_required(login_url='login')
def enroll_student_view(request, pk):
    course = Course.objects.get(pk=pk)
    if request.user != course.created_by:
        raise Http404("You are not allowed to enroll students")
    if request.method == 'POST':
        form = EnrollStudentsForm(request.POST, course=course)
        if form.is_valid():
            students = form.cleaned_data['enrolled']
            course.enrolled.add(*students)
            messages.success(request, f'Successfully enrolled {len(students)} student(s).')
            return redirect('lecturepage', pk=pk)
        else:
            messages.error(request, 'There was an error processing your request.')
    else:
        form = EnrollStudentsForm(course=course)
    return render(request, 'enroll.html', {'form': form})


@login_required(login_url='login')
def viewEnrollment(request, pk):
    course = Course.objects.get(id=pk)
    if request.user != course.created_by:
        raise Http404("You are not allowed to delete this lecture")
    enrolled = course.enrolled.all()
    context = {'course': course, 'enrolled': enrolled}
    return render(request, 'enrollment.html', context)
