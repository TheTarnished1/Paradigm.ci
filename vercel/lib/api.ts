export type Mode = "assistant" | "general";

export type Setup = {
  ci_name: string;
  business_name: string;
  base_personality: string;
  core_directive: string;
};

export type Project = { id: string; name: string; documents: string[] };
export type ProjectList = { projects: Project[]; current: string };

export type Me = {
  username: string;
  setup: Setup;
  /** The current project's documents */
  documents: string[];
  projects: Project[];
  project: string;
  plan: { label: string; messages_per_day: number; tool_calls: number };
  models: { id: string; label: string }[];
  more_models: boolean;
  plans: PlanSummary[];
};

/** Older chats stored sources as plain text, newer ones as objects with an optional link. */
export type Source = string | { label: string; url?: string };

export type Message = {
  role: "user" | "assistant";
  content: string;
  sources: Source[];
  error: boolean;
  /** Suggested next questions, only for replies written in this visit */
  followups?: string[];
  id?: number;
  /** How many versions a regenerated reply has, and which one is shown */
  versions?: number;
  version?: number;
};

export type ChatSummary = { id: string; title: string; updated: number; pinned: boolean };

export type Memory = { id: number; content: string };

export type ChatRequest = {
  message: string;
  mode: Mode;
  conversation_id: string | null;
  model: string | null;
  /** Editing or regenerating keeps this many saved messages and replaces the rest */
  keep?: number;
  research?: boolean;
  web?: boolean;
  memory?: boolean;
  documents_only?: boolean;
  followups?: boolean;
  /** Writes a new version of the last reply, keeping the old one */
  regenerate?: boolean;
  temporary?: boolean;
  history?: { role: Message["role"]; content: string }[];
};

export type ChatEvent =
  | { type: "conversation"; id: string }
  | { type: "text"; text: string }
  | { type: "status"; text: string }
  | { type: "done"; sources: Source[]; followups?: string[]; id?: number | null; versions?: number; version?: number }
  | { type: "error"; text: string };

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function failure(response: Response) {
  let message = "Something went wrong. Try again.";
  try {
    const detail = (await response.json()).detail;
    // Validation errors arrive as a list, and aren't written for people
    if (typeof detail === "string") message = detail;
  } catch {}
  return new ApiError(response.status, message);
}

export async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Couldn't reach Paradigm. Check your connection and try again.");
  }
  if (!response.ok) throw await failure(response);
  return response.json();
}

/** Sets the current project's documents, keeping both copies of them in step. */
export function withDocuments(me: Me, documents: string[]): Me {
  return { ...me, documents, projects: me.projects.map((p) => (p.id === me.project ? { ...p, documents } : p)) };
}

export function withProjects(me: Me, { projects, current }: ProjectList): Me {
  return { ...me, projects, project: current, documents: projects.find((p) => p.id === current)?.documents ?? [] };
}

export async function uploadDocuments(files: File[]): Promise<{ documents: string[] }> {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  const response = await fetch("/api/documents", { method: "POST", body: form });
  if (!response.ok) throw await failure(response);
  return response.json();
}

export type PlanSummary = {
  label: string;
  messages: number;
  research: number;
  uploads: number;
  tool_calls: number;
  models: string[];
};

export type Allowance = { left: number; of: number };
export type Usage = { messages: Allowance; research: Allowance; uploads: Allowance; busy: boolean };

export type SearchResult = { id: string; title: string; mode: Mode; snippet: string };

/** Sends a message and calls onEvent for each piece of the reply as it arrives. */
export async function sendChat(
  body: ChatRequest,
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
  onStart?: () => void,
) {
  let response: Response;
  try {
    response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) return;
    throw new ApiError(0, "Couldn't reach Paradigm. Check your connection and try again.");
  }
  if (!response.ok || !response.body) throw await failure(response);
  onStart?.();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (!line.trim()) continue;
        const event: ChatEvent = JSON.parse(line);
        if (event.type === "done" || event.type === "error") finished = true;
        onEvent(event);
      }
    }
  } catch (error) {
    // Stopping a reply cancels the stream on purpose
    if (!signal?.aborted && !finished) throw new ApiError(0, "The connection dropped before the reply finished.");
  }
  if (!finished && !signal?.aborted) throw new ApiError(0, "The reply was cut off before it finished. Try again.");
}
