import {searchResponse} from './search-response.model';

export interface ChatMessage {
    id: number;
    role: 'user' | 'assistant';
    content: string;
    timestamp: Date;
    response?: searchResponse;
}