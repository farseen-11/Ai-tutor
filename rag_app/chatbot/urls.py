from django.urls import path
from .views import home, chatbot

urlpatterns = [

    path("", home, name="home"),

    path("chat/", chatbot, name="chatbot"),

]

