export interface MediaImage{
    id: string;
    date: string;
    neighbourhood: string;
    district: string;
    url: string;
    latitude?: number;
    longitude?: number;
}

export interface MediaGroup{
    label: string;
    images: MediaImage[];
}

export interface searchResponse{
    answer: string;
    action: string;
    media_action?: string;
    media: MediaGroup[];
}