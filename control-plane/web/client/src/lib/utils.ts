import { type ClassValue, clsx } from "clsx";
import { extendTailwindMerge } from "tailwind-merge";

/**
 * The theme's type roles (tailwind.config.js fontSize) are sizes, not colours. Without this, twMerge reads
 * `text-meta` as a text colour and drops `text-primary-foreground` beside it, which blanked the primary pill.
 */
const twMerge = extendTailwindMerge({
  extend: {
    classGroups: {
      "font-size": [{ text: ["nano", "micro", "micro-plus", "ui", "body", "meta", "heading", "title", "figure"] }],
    },
  },
});

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
