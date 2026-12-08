"use client";

import { KeyboardEvent, useEffect, useRef, useState } from "react";
import { api, SearchResult } from "@/lib/api";

type Props = { onOpen: (result: SearchResult) => void; onClose: () => void };

/** Finds a chat by anything said in it. Opened with Ctrl+K. */
export default function SearchDialog({ onOpen, onClose }: Props) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[]>([]);
  const [state, setState] = useState<"idle" | "searching" | "done" | "failed">("idle");
  const [selected, setSelected] = useState(0);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);

  useEffect(() => {
    const term = query.trim();
    setResults([]);
    setSelected(0);
    if (term.length < 2) return setState("idle");
    setState("searching");
    let current = true;
    // Wait for a pause in typing, and ignore answers to older searches
    const timer = setTimeout(() => {
      api<SearchResult[]>(`search?q=${encodeURIComponent(term)}`)
        .then((found) => {
          if (!current) return;
          setResults(found);
          setState("done");
        })
        .catch(() => current && setState("failed"));
    }, 250);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [query]);

  function handleKey(event: KeyboardEvent) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      if (results.length) setSelected((selected + step + results.length) % results.length);
    } else if (event.key === "Enter" && results[selected]) {
      event.preventDefault();
      onOpen(results[selected]);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="glass dialog search-dialog"
      aria-label="Search all chats"
      onClose={onClose}
      onClick={(event) => event.target === dialogRef.current && dialogRef.current?.close()}
    >
      <input
        autoFocus
        value={query}
        maxLength={100}
        placeholder="Search everything you've said"
        aria-label="Search all chats"
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={handleKey}
      />
      <ul>
        {results.map((result, index) => (
          <li key={result.id}>
            <button className={index === selected ? "result selected" : "result"} onClick={() => onOpen(result)}>
              <span className="result-title">{result.title}</span>
              {result.snippet && <span className="small muted">{result.snippet}</span>}
            </button>
          </li>
        ))}
      </ul>
      <p className="small muted" role="status">
        {state === "searching" && "Searching..."}
        {state === "failed" && "Couldn't search. Try again."}
        {state === "done" && results.length === 0 && "Nothing found."}
      </p>
    </dialog>
  );
}
