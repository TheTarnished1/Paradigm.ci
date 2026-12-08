// Turning chats into text people can paste or keep.
import { Message } from "@/lib/api";

/** A reply without Markdown symbols. Code keeps its content. */
export function plainText(markdown: string) {
  return markdown
    .split(/(```[\s\S]*?```)/g)
    .map((part) =>
      part.startsWith("```")
        ? part.replace(/^```[^\n]*\n?|\n?```$/g, "")
        : part
            .replace(/!?\[([^\]]+)\]\(([^)]+)\)/g, "$1 ($2)")
            .replace(/^#{1,6}\s+/gm, "")
            .replace(/^>\s?/gm, "")
            .replace(/\*\*([^*]+)\*\*|__([^_]+)__/g, "$1$2")
            .replace(/(^|[^\w*])\*([^*\n]+)\*(?!\w)/g, "$1$2")
            .replace(/`([^`]+)`/g, "$1"),
    )
    .join("");
}

export function chatMarkdown(title: string, messages: Message[], assistant: string) {
  const turns = messages
    .filter((message) => !message.error)
    .map((message) => `## ${message.role === "user" ? "You" : assistant}\n\n${message.content.trim()}`);
  return `# ${title}\n\n${turns.join("\n\n")}\n`;
}

export function saveFile(name: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: "text/markdown" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${name.replace(/[^\p{L}\p{N} _-]/gu, "").trim().slice(0, 60) || "chat"}.md`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
