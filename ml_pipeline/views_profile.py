from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.contrib.auth import update_session_auth_hash
from django.contrib.auth.forms import PasswordChangeForm


@login_required
def profile_view(request):
    """Profile settings page – handles both GET and POST"""
    if request.method == 'POST':
        action = request.POST.get('action', 'profile')

        if action == 'profile':
            user = request.user
            user.email = request.POST.get('email', user.email).strip()
            user.first_name = request.POST.get('first_name', user.first_name).strip()
            user.last_name = request.POST.get('last_name', user.last_name).strip()
            user.save()
            messages.success(request, 'Profile updated successfully.')
            return redirect('profile')

        elif action == 'password':
            form = PasswordChangeForm(request.user, request.POST)
            if form.is_valid():
                user = form.save()
                # Keep the user logged in after password change
                update_session_auth_hash(request, user)
                messages.success(request, 'Password changed successfully.')
            else:
                for field, errors in form.errors.items():
                    for error in errors:
                        messages.error(request, f'{error}')
            return redirect('profile')

    return render(request, 'account/profile.html')
