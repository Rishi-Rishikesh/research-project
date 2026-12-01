import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { ArrowUpRight, Bot, CircleAlert, LoaderCircle, MessageSquare, Plus, Send, ShieldCheck, UserRound } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";
import { api, APIError } from "../api/client";
import type { ChatTurn, CitationResolution, Conversation, ConversationHistory } from "../api/types";
import { PageIntro } from "../components/PageIntro";
import { ErrorState, InfoState, LoadingState } from "../components/StatusMessage";

const ACTIVE_CONVERSATION_KEY = "truthlens.c3.activeConversation";

function ChatCitationList({ citations }: { citations: CitationResolution | undefined }) {
  if (!citations) return null;
  if (citations.resolution_status === "not_citable") return <div className="citation-note">No supported citations were returned for this answer.</div>;
  if (citations.citations.length === 0) return null;
  return (
    <div className="chat-citations">
      <div className="chat-citations-label"><ShieldCheck size={14} /> Evidence cited</div>
      {citations.citations.map((citation) => (
        <div className="chat-citation" key={citation.evidence_id}>
          <code>{citation.evidence_id}</code>
          <div className="chat-citation-copy"><span>{citation.source_name || citation.source_identifier || "Source metadata unavailable"}</span>{citation.evidence_excerpt && <small>{citation.evidence_excerpt}</small>}</div>
          {citation.source_url && <a href={citation.source_url} target="_blank" rel="noreferrer" aria-label={`Open source for ${citation.evidence_id}`}><ArrowUpRight size={13} /></a>}
          {citation.citation_status !== "resolved" && <small>{citation.citation_status.replaceAll("_", " ")}</small>}
        </div>
      ))}
    </div>
  );
}

export function ChatPage() {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [savedConversations, setSavedConversations] = useState<Conversation[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [citations, setCitations] = useState<Record<string, CitationResolution>>({});
  const [datasetId, setDatasetId] = useState("");
  const [message, setMessage] = useState("");
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [creating, setCreating] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const location = useLocation();
  const routeContext = (location.state || {}) as { datasetId?: string | null; contentId?: string; analysisId?: string };

  async function attachCitations(history: ConversationHistory) {
    const eligible = history.turns.filter((turn) => turn.role === "assistant" && turn.generation_status === "succeeded");
    const entries = await Promise.all(eligible.map(async (turn) => {
      try {
        const resolution = await api.resolveCitations(history.conversation.conversation_id, turn.turn_id);
        return [turn.turn_id, resolution] as const;
      } catch {
        return null;
      }
    }));
    setCitations(Object.fromEntries(entries.filter((entry): entry is NonNullable<typeof entry> => entry !== null)));
  }

  async function loadConversation(id: string) {
    setLoadingHistory(true);
    setError(null);
    try {
      const history = await api.getConversationHistory(id);
      setConversation(history.conversation);
      setTurns(history.turns);
      await attachCitations(history);
    } catch (err) {
      setError(err instanceof APIError ? err.message : "Conversation history could not be loaded.");
      if (err instanceof APIError && err.status === 404) {
        sessionStorage.removeItem(ACTIVE_CONVERSATION_KEY);
        setConversation(null);
        setTurns([]);
      }
    } finally {
      setLoadingHistory(false);
    }
  }

  useEffect(() => {
    if (routeContext.analysisId || routeContext.contentId) {
      // Analysis results create a conversation anchored to the selected post.
      // Ignore the generic session thread so this route context is not lost.
      sessionStorage.removeItem(ACTIVE_CONVERSATION_KEY);
      void createConversation(routeContext);
      return;
    }
    const stored = sessionStorage.getItem(ACTIVE_CONVERSATION_KEY);
    if (stored) void loadConversation(stored);
  }, []);

  useEffect(() => {
    void api.listConversations().then(setSavedConversations).catch(() => setSavedConversations([]));
  }, [conversation?.conversation_id]);

  useEffect(() => {
    scrollRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  const assistantTurns = useMemo(() => turns.filter((turn) => turn.role === "assistant"), [turns]);

  async function createConversation(context?: { datasetId?: string | null; contentId?: string; analysisId?: string }) {
    setCreating(true);
    setError(null);
    try {
      const created = await api.createConversation(context ? {
        ...(context.datasetId ? { dataset_id: context.datasetId } : {}),
        ...(context.contentId ? { content_id: context.contentId } : {}),
        ...(context.analysisId ? { analysis_id: context.analysisId } : {}),
      } : (datasetId.trim() ? { dataset_id: datasetId.trim() } : undefined));
      setConversation(created);
      setTurns([]);
      setCitations({});
      sessionStorage.setItem(ACTIVE_CONVERSATION_KEY, created.conversation_id);
    } catch (err) {
      setError(err instanceof APIError ? err.message : "A conversation could not be created.");
    } finally {
      setCreating(false);
    }
  }

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!conversation || !message.trim()) return;
    const currentMessage = message.trim();
    setMessage("");
    setSending(true);
    setError(null);
    try {
      const response = await api.sendMessage(conversation.conversation_id, currentMessage);
      setTurns((current) => [...current, response.user_turn, response.assistant_turn]);
      if (response.generation_status === "failed") {
        setError(response.error?.message || "The answer could not be generated. The failed turn was saved.");
      } else if (response.generation_status === "succeeded") {
        try {
          const resolution = await api.resolveCitations(conversation.conversation_id, response.assistant_turn.turn_id);
          setCitations((current) => ({ ...current, [response.assistant_turn.turn_id]: resolution }));
        } catch {
          // The evidence snapshot on the turn still remains visible in history.
        }
      }
    } catch (err) {
      setError(err instanceof APIError ? err.message : "The message could not be sent.");
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="page-stack chat-page">
      <PageIntro eyebrow="CONVERSATION WORKSPACE" title="AI research chat" description="Ask a question, inspect source-backed answers, and continue with follow-ups in a persisted conversation." actions={conversation ? <button className="button button-outline" onClick={() => navigate("/feedback", { state: { conversationId: conversation.conversation_id, assistantTurnId: assistantTurns.at(-1)?.turn_id } })} disabled={!assistantTurns.length}>Rate latest answer</button> : undefined} />

      {!conversation ? (
        <section className="panel chat-start-panel">
          <div className="chat-start-icon"><MessageSquare size={23} /></div>
          <div className="eyebrow">NEW CONVERSATION</div>
          <h2>Start a grounded research thread</h2>
          <p>The API stores conversation turns and evidence snapshots for citations. A conversation opened from an analysis is linked to that post and analysis.</p>
          {(routeContext.analysisId || routeContext.contentId) && <div className="selected-post-banner">Opening a conversation for the selected analysis…</div>}
          <label className="field-label" htmlFor="chat-dataset">Dataset ID <span className="optional-mark">Optional</span></label>
          <input id="chat-dataset" className="text-input chat-dataset-input" value={datasetId} onChange={(event) => setDatasetId(event.target.value)} placeholder="Search across configured datasets" maxLength={128} />
          {error && <ErrorState message={error} />}
          <button className="button button-primary" onClick={() => void createConversation()} disabled={creating}>{creating ? <><LoaderCircle className="spin" size={16} /> Creating...</> : <>Create conversation <Plus size={16} /></>}</button>
          {savedConversations.length > 0 && <div className="saved-conversations"><div className="eyebrow">RECENT CONVERSATIONS</div>{savedConversations.map((item) => <button type="button" key={item.conversation_id} onClick={() => { sessionStorage.setItem(ACTIVE_CONVERSATION_KEY, item.conversation_id); void loadConversation(item.conversation_id); }}><strong>{item.dataset_id || "All datasets"}</strong><span>{item.content_id ? `Post ${item.content_id.slice(0, 12)} · ` : ""}{new Date(item.updated_at).toLocaleString()}</span></button>)}</div>}
        </section>
      ) : (
        <section className="panel chat-panel">
          <div className="chat-toolbar">
            <div><div className="eyebrow">ACTIVE THREAD</div><strong>{conversation.dataset_id || "All configured datasets"}</strong><small>Conversation {conversation.conversation_id.slice(0, 8)}…</small></div>
            <button className="button button-outline button-small" onClick={() => { setConversation(null); setTurns([]); setError(null); sessionStorage.removeItem(ACTIVE_CONVERSATION_KEY); }}><Plus size={15} /> New thread</button>
          </div>

          {error && <ErrorState message={error} retry={error.includes("history") && conversation ? () => void loadConversation(conversation.conversation_id) : undefined} />}
          {loadingHistory ? <LoadingState label="Loading saved conversation" /> : (
            <div className="chat-transcript" aria-label="Conversation messages">
              {!turns.length && <div className="chat-empty"><div className="chat-empty-mark"><Bot size={22} /></div><strong>Ask about a claim or source</strong><span>The assistant will retrieve evidence scoped to this conversation.</span></div>}
              {turns.map((turn) => turn.role === "user" ? (
                <article className="message-row message-user" key={turn.turn_id}><div className="message-avatar user-avatar"><UserRound size={17} /></div><div className="message-body"><div className="message-meta"><strong>You</strong><time>{new Date(turn.timestamp).toLocaleString()}</time></div><p>{turn.content}</p></div></article>
              ) : (
                <article className="message-row message-assistant" key={turn.turn_id}><div className="message-avatar assistant-avatar"><Bot size={17} /></div><div className="message-body"><div className="message-meta"><strong>TruthLens C3</strong><span className={`turn-status turn-${turn.generation_status}`}>{turn.generation_status.replaceAll("_", " ")}</span><time>{new Date(turn.timestamp).toLocaleString()}</time></div><p>{turn.content || "The response was not generated."}</p>{turn.generation_status === "abstained" && <div className="abstention-inline"><CircleAlert size={15} /> {turn.warnings?.join(" ") || "The assistant abstained because the available evidence did not support an answer."}</div>}<ChatCitationList citations={citations[turn.turn_id]} />{turn.evidence_ids.length > 0 && <div className="turn-evidence-ids">Evidence IDs {turn.evidence_ids.map((id) => <code key={id}>{id}</code>)}</div>}
                  {turn.generation_status !== "failed" && <button className="inline-feedback" onClick={() => navigate("/feedback", { state: { conversationId: conversation.conversation_id, assistantTurnId: turn.turn_id } })}>Rate this answer <ArrowUpRight size={13} /></button>}
                </div></article>
              ))}
              {sending && <div className="typing-row"><span /><span /><span /> Retrieving and generating</div>}
              <div ref={scrollRef} />
            </div>
          )}

          <form className="chat-composer" onSubmit={send}>
            <textarea aria-label="Message" value={message} onChange={(event) => setMessage(event.target.value)} placeholder="Ask a question or follow up on the evidence..." maxLength={20_000} rows={2} disabled={sending || conversation.status !== "active"} />
            <div className="composer-foot"><span><ShieldCheck size={14} /> Answers are checked against retrieved text.</span><button className="button button-primary" type="submit" disabled={!message.trim() || sending || conversation.status !== "active"}>{sending ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />} Send</button></div>
          </form>
          {conversation.status !== "active" && <InfoState title="Conversation closed">This conversation is read-only. Create a new thread to continue.</InfoState>}
        </section>
      )}
    </div>
  );
}
