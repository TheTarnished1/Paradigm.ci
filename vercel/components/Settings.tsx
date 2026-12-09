"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import { api, ApiError, Me, Memory, Setup, uploadDocuments, withDocuments } from "@/lib/api";
import { CREDIT, PrivacyNotice } from "./Privacy";

export type Tab = "plan" | "setup" | "memory" | "status" | "account" | "privacy";
const TABS: [Tab, string][] = [
  ["setup", "Setup"],
  ["memory", "Memory"],
  ["status", "Status"],
  ["account", "Account"],
  ["plan", "Plan"],
  ["privacy", "Privacy"],
];

type Props = {
  me: Me;
  model: string;
  onChanged: (me: Me) => void;
  onSignedOut: () => void;
  onClose: () => void;
};

const message = (error: unknown) => (error instanceof Error ? error.message : "Something went wrong. Try again.");

function SetupTab({ me, onChanged }: Pick<Props, "me" | "onChanged">) {
  const [setup, setSetup] = useState<Setup>(me.setup);
  const [files, setFiles] = useState<File[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState("");
  const field = (key: keyof Setup) => ({
    value: setup[key],
    onChange: (event: { target: { value: string } }) => setSetup({ ...setup, [key]: event.target.value }),
  });

  async function save(event: FormEvent) {
    event.preventDefault();
    setError("");
    setSaved("");
    setBusy(true);
    try {
      const documents = files.length ? (await uploadDocuments(files)).documents : me.documents;
      await api("setup", "PUT", setup);
      onChanged({ ...withDocuments(me, documents), setup });
      setFiles([]);
      setSaved("Saved");
    } catch (failure) {
      setError(message(failure));
    } finally {
      setBusy(false);
    }
  }

  async function removeDocument(documentName: string) {
    try {
      const { documents } = await api<{ documents: string[] }>(`documents?name=${encodeURIComponent(documentName)}`, "DELETE");
      onChanged(withDocuments(me, documents));
    } catch (failure) {
      setError(message(failure));
    }
  }

  return (
    <form className="form" onSubmit={save}>
      <label>
        Assistant name
        <input {...field("ci_name")} maxLength={40} required />
      </label>
      <label>
        Who it works for
        <input {...field("business_name")} maxLength={80} placeholder="Your name or your business" />
      </label>
      <label>
        Personality
        <textarea {...field("base_personality")} maxLength={300} rows={2} placeholder="Warm and patient, with plain language." />
      </label>
      <label>
        What it should do
        <textarea {...field("core_directive")} maxLength={1000} rows={3} placeholder="Answer customer questions using our documents." />
      </label>
      <label>
        Documents it can answer from
        <input
          type="file"
          accept="application/pdf"
          multiple
          onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
        />
        <span className="small muted">
          Up to 5 PDFs and 4 MB at a time, added to the current project. A file with the same name replaces the old one.
        </span>
      </label>
      {me.documents.length > 0 && (
        <ul className="docs small">
          {me.documents.map((documentName) => (
            <li key={documentName}>
              {documentName}{" "}
              <button type="button" className="link" onClick={() => removeDocument(documentName)}>
                Remove
              </button>
            </li>
          ))}
        </ul>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {saved && (
        <p className="success" role="status">
          {saved}
        </p>
      )}
      <button className="button primary wide" disabled={busy}>
        {busy ? "Saving..." : "Save"}
      </button>
    </form>
  );
}

function MemoryTab() {
  const [memories, setMemories] = useState<Memory[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<Memory[]>("memories").then(setMemories).catch((failure) => setError(message(failure)));
  }, []);

  async function forget(path: string, keep: (memory: Memory) => boolean) {
    setError("");
    try {
      await api(path, "DELETE");
      setMemories((list) => (list ?? []).filter(keep));
    } catch (failure) {
      setError(message(failure));
    }
  }

  return (
    <div className="form">
      <p className="small muted">
        Paradigm remembers useful things you tell it, like your name, work or goals, to give better answers. Ask it to
        remember something, or delete anything here. Temporary chats never add memories.
      </p>
      {memories === null && !error && <p role="status">Loading...</p>}
      {memories?.length === 0 && <p className="muted">Nothing saved yet.</p>}
      {memories && memories.length > 0 && (
        <ul className="memory-list">
          {memories.map((memory) => (
            <li key={memory.id}>
              <span>{memory.content}</span>
              <button
                className="icon-button small"
                aria-label={`Forget: ${memory.content}`}
                title="Forget"
                onClick={() => forget(`memories/${memory.id}`, (item) => item.id !== memory.id)}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {memories && memories.length > 0 && (
        <button className="button danger wide" onClick={() => forget("memories", () => false)}>
          Forget everything
        </button>
      )}
    </div>
  );
}

function StatusTab({ me, model }: Pick<Props, "me" | "model">) {
  const [checks, setChecks] = useState<Record<string, boolean> | null>(null);
  const [failed, setFailed] = useState(false);
  const label = me.models.find((item) => item.id === model)?.label ?? model;

  useEffect(() => {
    api<Record<string, boolean>>("status")
      .then(setChecks)
      .catch(() => setFailed(true));
  }, []);

  const online = checks && Object.values(checks).every(Boolean);
  return (
    <div className="status">
      {!checks && !failed && <p role="status">Checking...</p>}
      {(checks || failed) && (
        <p className={online ? "pill online" : "pill offline"} role="status">
          {online ? "Online" : "Something isn't working"}
        </p>
      )}
      <dl>
        <dt>Plan</dt>
        <dd>
          {me.plan.label} ({me.plan.messages_per_day} messages a day, {me.plan.tool_calls} tool calls a message)
        </dd>
        <dt>Model</dt>
        <dd>{label}</dd>
        <dt>Assistant</dt>
        <dd>{me.setup.ci_name}</dd>
        <dt>Documents</dt>
        <dd>{me.documents.length ? me.documents.join(", ") : "None"}</dd>
        {checks &&
          Object.entries(checks).map(([name, working]) => (
            <div key={name} className="status-row">
              <dt>{name}</dt>
              <dd>{working ? "Online" : "Offline"}</dd>
            </div>
          ))}
      </dl>
    </div>
  );
}

function AccountTab({ me, onSignedOut }: Pick<Props, "me" | "onSignedOut">) {
  const [code, setCode] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [followups, setFollowups] = useState(() => localStorage.getItem("paradigm-followups") !== "off");

  async function logOut() {
    try {
      await api("logout", "POST");
      onSignedOut();
    } catch (failure) {
      setError(message(failure));
    }
  }

  async function newCode() {
    setError("");
    try {
      setCode((await api<{ recovery_code: string }>("recovery-code", "POST")).recovery_code);
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 401) onSignedOut();
      else setError(message(failure));
    }
  }

  async function deleteAccount(event: FormEvent) {
    event.preventDefault();
    setError("");
    try {
      await api("delete-account", "POST", { password });
      onSignedOut();
    } catch (failure) {
      setError(message(failure));
    }
  }

  return (
    <div className="form">
      <p>
        Logged in as <strong>{me.username}</strong>
      </p>
      <label className="check">
        <input
          type="checkbox"
          checked={followups}
          onChange={(event) => {
            localStorage.setItem("paradigm-followups", event.target.checked ? "on" : "off");
            setFollowups(event.target.checked);
          }}
        />
        Suggest follow-up questions
      </label>
      <button className="button wide" onClick={logOut}>
        Log out
      </button>
      <button className="button wide" onClick={newCode}>
        Create a new recovery code
      </button>
      {code && (
        <div role="status">
          <code className="code-box">{code}</code>
          <p className="small muted">Save this now, because it won&apos;t be shown again. It replaces any older code.</p>
        </div>
      )}
      <a className="button wide" href="/api/export" download="paradigm-data.json">
        Download my data
      </a>
      <details className="danger-zone">
        <summary>Delete my account</summary>
        <form className="form" onSubmit={deleteAccount}>
          <p className="small">This permanently deletes your account, chats, setup and documents.</p>
          <label>
            Your password
            <input
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              required
            />
          </label>
          <button className="button danger wide">Delete my account</button>
        </form>
      </details>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <p className="small muted">{CREDIT}</p>
    </div>
  );
}

// Where "Upgrade" goes: a payment page or contact form. Set NEXT_PUBLIC_UPGRADE_URL in Vercel and redeploy.
const UPGRADE_URL = process.env.NEXT_PUBLIC_UPGRADE_URL;

function PlanTab({ me }: Pick<Props, "me">) {
  return (
    <div className="form">
      <div className="plans">
        {me.plans.map((plan) => (
          <section key={plan.label} className={plan.label === me.plan.label ? "plan current" : "plan"}>
            <h3>
              {plan.label}
              {plan.label === me.plan.label && <span className="small muted"> your plan</span>}
            </h3>
            <ul className="small">
              <li>{plan.messages} messages a day</li>
              <li>{plan.research} deep research runs a day</li>
              <li>{plan.uploads} document uploads a day</li>
              <li>Up to {plan.tool_calls} searches per reply</li>
              <li>{plan.models.join(", ")}</li>
            </ul>
          </section>
        ))}
      </div>
      <p className="small muted">Daily limits also depend on how busy Paradigm is for everyone.</p>
      {me.plan.label === "Free" &&
        (UPGRADE_URL ? (
          <a className="button primary wide" href={UPGRADE_URL} target="_blank" rel="noopener noreferrer">
            Upgrade to Paid
          </a>
        ) : (
          <p role="status">
            Upgrading online isn&apos;t available yet. Ask whoever runs this Paradigm to switch{" "}
            <strong>{me.username}</strong> to Paid.
          </p>
        ))}
    </div>
  );
}

export default function Settings({ me, model, onChanged, onSignedOut, onClose, start = "setup" }: Props & { start?: Tab }) {
  const [tab, setTab] = useState<Tab>(start);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);

  return (
    <dialog
      ref={dialogRef}
      className="glass dialog"
      aria-label="Settings"
      onClose={onClose}
      onClick={(event) => event.target === dialogRef.current && dialogRef.current?.close()}
    >
      <div className="dialog-inner">
        <header className="dialog-head">
          <h2 className="dialog-title">Settings</h2>
          <button className="icon-button" aria-label="Close settings" onClick={() => dialogRef.current?.close()}>
            ×
          </button>
        </header>
        <div className="tabs" role="tablist" aria-label="Settings">
          {TABS.map(([id, label]) => (
            <button
              key={id}
              role="tab"
              aria-selected={tab === id}
              className={tab === id ? "tab active" : "tab"}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
        {tab === "plan" && <PlanTab me={me} />}
        {tab === "setup" && <SetupTab me={me} onChanged={onChanged} />}
        {tab === "memory" && <MemoryTab />}
        {tab === "status" && <StatusTab me={me} model={model} />}
        {tab === "account" && <AccountTab me={me} onSignedOut={onSignedOut} />}
        {tab === "privacy" && (
          <div className="prose small">
            <PrivacyNotice />
          </div>
        )}
      </div>
    </dialog>
  );
}
