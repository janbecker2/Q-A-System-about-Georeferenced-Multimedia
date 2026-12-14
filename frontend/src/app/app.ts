import { AfterViewInit, Component, ElementRef, OnDestroy, signal, ViewChild } from '@angular/core';
import { RouterOutlet } from '@angular/router';
import * as L from 'leaflet';
import { ChatMessage } from './models/chat-message.model';
import { Mock_Response } from './mocks/mock-response';
import { FormsModule } from '@angular/forms';
import { DatePipe } from '@angular/common';

@Component({
  imports: [RouterOutlet, FormsModule, DatePipe],
  selector: 'app-root',
  styleUrl: './app.scss',
  templateUrl: './app.html',
})
export class App implements AfterViewInit, OnDestroy {
  protected readonly title = signal('frontend');

  private map?: L.Map;

  //Chat properties
  question = '';
  messages = signal<ChatMessage[]>([]);
  private messageId = 0;

  @ViewChild('chatMessages')
  private chatMessages?: ElementRef<HTMLElement>;
  
  //Initialize the map after HTML has been rendered
  ngAfterViewInit(): void {
    this.initializeMap();
  }

  //Interactive map creation
  private initializeMap(): void {
    this.map = L.map('map', {
        center: [51.9607, 7.6261], // Center the map on Münster, Germany
        zoom: 13, // Set the initial zoom level
        zoomControl: false, // Enable zoom control
    });

    //Add openstreetmap tile layer to the map
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; openstreetmap contributors',
    }).addTo(this.map);

    //Position the zoom control to the top right corner
    L.control.zoom({
      position: 'topright',
    }).addTo(this.map);
  }

  //Send user question
  sendMessage(): void {
    const userQuestion = this.question.trim();
    if(!userQuestion) 
      {
        return;
      }

      const userMessage: ChatMessage = {
        id: ++this.messageId,
        role: 'user',
        content: userQuestion,
        timestamp: new Date(),
      };

      this.messages.update(messages => [...messages, userMessage]);

      //Clear the input field after sending the message
      this.question = '';

      //Simulate a backend response
      const assistantMessage: ChatMessage = {
        id: ++this.messageId,
        role: 'assistant',
        content: Mock_Response.answer,
        timestamp: new Date(),
        response: Mock_Response,
      }

      this.messages.update(messages => [...messages, assistantMessage]);

      this.scrollToBottom();
  }

  //Scroll to latest message in the chat
  private scrollToBottom(): void {
    requestAnimationFrame(() => {
      const container = this.chatMessages?.nativeElement;
      if(container) {
        container.scrollTop = container.scrollHeight;
      }
    });
  }

  //Clean up the map when the component is destroyed
  ngOnDestroy(): void {
    this.map?.remove();
  }
}
