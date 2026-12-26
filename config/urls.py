from django.contrib import admin
from django.urls import path
from django.contrib.auth import views as auth
from documents import views

urlpatterns = [path('admin/', admin.site.urls), path('', views.home, name='home'), path('signup/', views.signup, name='signup'), path('login/', auth.LoginView.as_view(template_name='login.html'), name='login'), path('logout/', auth.LogoutView.as_view(), name='logout'), path('upload/', views.upload, name='upload'), path('documents/<int:pk>/', views.chat, name='chat')]
