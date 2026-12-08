
import { useEffect, useRef, useState } from "react";

import {
  ArrowUp,
  BookOpen,
  Landmark,
  ScrollText,
  Zap,
  Plus,
  ExternalLink,
  Menu,
} from "lucide-react";

import {
  sendMessage,
  checkHealth,
  getConversations,
  getConversation,
} from "./api";

import type { Source } from "./api";
import type { ConversationSummary } from "./api";
import "./App.css";


interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  latency?: number;
}


const suggestions = [
  {
    icon: Zap,
    title: "Greek mythology",
    prompt: "Who is Zeus?",
  },
  {
    icon: BookOpen,
    title: "Ancient philosophy",
    prompt: "What things are within our control?",
  },
  {
    icon: ScrollText,
    title: "Literary passages",
    prompt: "Tell me an ancient Greek story.",
  },
  {
    icon: Landmark,
    title: "Ancient history",
    prompt: "What caused the Peloponnesian War?",
  },
];


function App() {

  const [messages, setMessages] =
    useState<Message[]>([]);

  const [input, setInput] = useState("");

  const [sessionId, setSessionId] =
    useState<string | null>(null);

  const [loading, setLoading] = useState(false);

  const [online, setOnline] = useState(false);

  const [error, setError] = useState("");

  const [sidebarOpen, setSidebarOpen] =
    useState(true);

  const bottomRef = useRef<HTMLDivElement>(null);

  const busyRef = useRef(false);

  const [conversations, setConversations] =
  useState<ConversationSummary[]>([]);

  useEffect(() => {

    const updateHealth = async () => {
      setOnline(await checkHealth());
    };

    void updateHealth();

    const timer = window.setInterval(
      updateHealth, 15000
    );

    return () => window.clearInterval(timer);

  }, []);


  useEffect(() => {

    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });

  }, [messages, loading]);


  async function submitMessage(
    value: string = input
  ) {

    const message = value.trim();

    if (!message || busyRef.current) return;

    busyRef.current = true;

    setError("");
    setLoading(true);
    setInput("");

    setMessages(previous => [
      ...previous,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: message,
      },
    ]);

    try {

      const response = await sendMessage(
        message,
        sessionId
      );

      setSessionId(response.session_id);

      setMessages(previous => [
        ...previous,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.answer,
          sources: response.sources,
          latency: response.latency_ms,
        },
      ]);

      setOnline(true);
      void refreshConversations();
    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to Sophos."
      );

      setInput(message);

    } finally {

      busyRef.current = false;
      setLoading(false);
    }
  }


  
  function newChat() {

    if (busyRef.current) return;

    setMessages([]);
    setSessionId(null);
    setError("");
    setInput("");

    if (window.innerWidth <= 700) {
      setSidebarOpen(false);
    }
  }



  async function refreshConversations() {

    try {

      setConversations(
        await getConversations()
      );

    } catch {
      // The backend may still be starting.
    }
  }

  async function openConversation(id: string) {

    if (busyRef.current) return;

    busyRef.current = true;
    setLoading(true);

    try {

      const conversation = await getConversation(id);

      const restored: Message[] =
        conversation.history.flatMap(turn => [
          {
            id: crypto.randomUUID(),
            role: "user" as const,
            content: turn.user,
          },
          {
            id: crypto.randomUUID(),
            role: "assistant" as const,
            content: turn.assistant.answer,
            sources: turn.assistant.sources,
          },
        ]);

      setMessages(restored);
      setSessionId(id);
      setError("");
      setInput("");

      if (window.innerWidth <= 700) {
        setSidebarOpen(false);
      }

    } catch {

      setError("Unable to open conversation.");

    } finally {

      busyRef.current = false;
      setLoading(false);
    }
  }

  useEffect(() => {

    if (online) {
      void refreshConversations();
    }

  }, [online]);


  return (

    <div className="app">

      {sidebarOpen && (

        <aside className="sidebar">

          <div className="brand">
            <span className="brand-symbol">Σ</span>
            <span>Sophos</span>
          </div>

          <button
            className="new-chat"
            onClick={newChat}
            disabled={loading}
          >
            <Plus size={18} />
            New conversation
          </button>

          <p className="section-label">
            EXPLORE
          </p>

          {suggestions.map(item => (

            <button
              className="navigation-item"
              key={item.title}
              disabled={loading}
              onClick={() =>
                submitMessage(item.prompt)
              }
            >
              <item.icon size={18} />
              {item.title}
            </button>

          ))}

          <p className="section-label">
            RECENT CONVERSATIONS
          </p>

          <div className="conversation-history">

            {conversations.map(item => (

              <button
                key={item.id}
                disabled={loading}
                className={
                  item.id === sessionId
                    ? "history-item active"
                    : "history-item"
                }
                onClick={() =>
                  openConversation(item.id)
                }
                title={item.title}
              >
                {item.title}
              </button>

            ))}

          </div>

          <div className="sidebar-footer">
            <strong>Sophos v0.1</strong>
            <span>Local retrieval engine</span>
            <span>No external LLM APIs</span>
          </div>

        </aside>

      )}

      <main className="main">

        <header className="header">

          <button
            className="icon-button"
            aria-label="Toggle sidebar"
            onClick={() =>
              setSidebarOpen(!sidebarOpen)
            }
          >
            <Menu size={20} />
          </button>

          <span>Greek literature assistant</span>

          <div className="status">
            <span
              className={
                online ? "dot online" : "dot offline"
              }
            />
            {online ? "Online" : "Offline"}
          </div>

        </header>

        <section className="conversation">

          {messages.length === 0 ? (

            <div className="welcome">

              <Landmark
                size={68}
                strokeWidth={1}
                className="welcome-icon"
              />

              <h1>Wisdom of antiquity</h1>

              <p>
                Explore the mythology, philosophy,
                history and literature of ancient Greece.
              </p>

              <div className="suggestions">

                {suggestions.map(item => (

                  <button
                    className="suggestion"
                    key={item.title}
                    disabled={loading}
                    onClick={() =>
                      submitMessage(item.prompt)
                    }
                  >
                    <item.icon size={22} />
                    <strong>{item.title}</strong>
                    <span>{item.prompt}</span>
                  </button>

                ))}

              </div>

            </div>

          ) : (

            <div className="messages">

              {messages.map(message => (

                <article
                  key={message.id}
                  className={`message ${message.role}`}
                >

                  <div className="message-author">
                    {message.role === "user"
                      ? "You"
                      : "Σ  Sophos"}
                  </div>

                  <div className="message-content">
                    {message.content}
                  </div>

                  {!!message.sources?.length && (

                    <div className="sources">

                      <p>Literary sources</p>

                      {message.sources.map(source => (

                        <div
                          className="source"
                          key={source.passage_id}
                        >

                          <BookOpen size={17} />

                          <div>

                            <strong>{source.title}</strong>

                            <small>{source.author}</small>

                            {source.url &&
                              /^https?:\/\//i.test(source.url) && (

                              <a
                                href={source.url}
                                target="_blank"
                                rel="noopener noreferrer"
                              >
                                Read original text
                                <ExternalLink size={12} />
                              </a>

                            )}

                          </div>

                        </div>

                      ))}

                    </div>

                  )}

                  {message.latency !== undefined && (

                    <small className="latency">
                      {message.latency.toFixed(1)} ms
                    </small>

                  )}

                </article>

              ))}

              {loading && (
                <div className="thinking">
                  Searching ancient texts...
                </div>
              )}

            </div>

          )}

          <div ref={bottomRef} />

        </section>

        <div className="composer-area">

          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}

          <form
            className="composer"
            onSubmit={event => {
              event.preventDefault();
              void submitMessage();
            }}
          >

            <textarea
              value={input}
              maxLength={2000}
              rows={2}
              placeholder="Ask Sophos about ancient Greece..."
              onChange={event =>
                setInput(event.target.value)
              }
              onKeyDown={event => {

                if (
                  event.key === "Enter" &&
                  !event.shiftKey &&
                  !event.nativeEvent.isComposing
                ) {
                  event.preventDefault();
                  void submitMessage();
                }

              }}
            />

            <button
              type="submit"
              className="send"
              aria-label="Send message"
              disabled={
                loading || !input.trim()
              }
            >
              <ArrowUp size={21} />
            </button>

          </form>

          <p className="disclaimer">
            Sophos retrieves literary evidence.
            Retrieved passages may not fully answer
            every question.
          </p>

        </div>

      </main>

    </div>
  );
}

export default App;
