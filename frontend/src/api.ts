
const API_URL =
  import.meta.env.VITE_API_URL ??
  (import.meta.env.DEV
    ? "http://127.0.0.1:8000"
    : "");

export interface Source {
  passage_id: string;
  document_id: string;
  title: string;
  author: string;
  url: string | null;
  paragraph_start: number;
  paragraph_end: number;
}

export interface ChatResponse {
  session_id: string;
  answer: string;
  intent: string;
  sources: Source[];
  latency_ms: number;
}

export async function sendMessage(
  message: string,
  sessionId: string | null
): Promise<ChatResponse> {

  const response = await fetch(
    `${API_URL}/api/chat`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message,
        session_id: sessionId,
      }),
    }
  );

  if (!response.ok) {

    if (response.status === 404) {
      throw new Error(
        "Conversation expired. Start a new chat."
      );
    }

    throw new Error(
      `Request failed: ${response.status}`
    );
  }

  return response.json();
}

export async function checkHealth(): Promise<boolean> {

  try {

    const response = await fetch(
      `${API_URL}/api/health`
    );

    return response.ok;

  } catch {

    return false;
  }
}

export async function deleteSession(
  sessionId: string
): Promise<void> {

  await fetch(
    `${API_URL}/api/sessions/${sessionId}`,
    { method: "DELETE" }
  );
}


export interface ConversationSummary {
  id: string;
  title: string;
  updated_at: string;
}

export interface StoredConversation {
  id: string;
  title: string;
  history: {
    user: string;
    assistant: {
      answer: string;
      intent: string;
      sources: Source[];
    };
  }[];
}

export async function getConversations():
  Promise<ConversationSummary[]> {

  const response = await fetch(
    `${API_URL}/api/conversations`
  );

  if (!response.ok) {
    throw new Error("Unable to load conversations.");
  }

  return response.json();
}

export async function getConversation(
  id: string
): Promise<StoredConversation> {

  const response = await fetch(
    `${API_URL}/api/conversations/${id}`
  );

  if (!response.ok) {
    throw new Error("Unable to open conversation.");
  }

  return response.json();
}
