// Read aloud with the best voice the visitor's browser already has.

// Best first. Edge's "Natural" voices and Google's are far better than the old built-in ones.
const GOOD = [/natural/i, /neural|premium|enhanced/i, /google/i, /siri|daniel|arthur|serena/i];
const BRITISH_MAN = /ryan|thomas|daniel|arthur|george|uk english male/i;

export function bestVoice(voices: SpeechSynthesisVoice[], language: string) {
  const base = language.slice(0, 2).toLowerCase();
  const rank = (voice: SpeechSynthesisVoice) => {
    const tier = GOOD.findIndex((pattern) => pattern.test(voice.name));
    const lang = voice.lang.replace("_", "-").toLowerCase();
    return (
      (tier < 0 ? 0 : (GOOD.length - tier) * 100) +
      // For English, a British man's voice, like the one the Paradigm drone uses
      (base === "en" && lang === "en-gb" ? 10 : 0) +
      (base === "en" && BRITISH_MAN.test(voice.name) ? 5 : 0) +
      (lang === language.toLowerCase() ? 1 : 0)
    );
  };
  const spoken = voices.filter((voice) => voice.lang.toLowerCase().startsWith(base));
  return spoken.sort((a, b) => rank(b) - rank(a))[0] ?? null;
}

/** Short pieces split at sentence ends. Some browsers cut a long utterance off after about 15 seconds. */
export function pieces(text: string, most = 200) {
  const found: string[] = [];
  for (const sentence of text.split(/(?<=[.!?])\s+|\n+/)) {
    let rest = sentence.trim();
    while (rest.length > most) {
      const space = rest.lastIndexOf(" ", most);
      const cut = space > 0 ? space : most;
      found.push(rest.slice(0, cut));
      rest = rest.slice(cut).trim();
    }
    if (rest) found.push(rest);
  }
  return found;
}
