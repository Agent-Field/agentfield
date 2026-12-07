import { useState } from "react";
import type { FormEvent } from "react";
import { useAuth } from "../contexts/AuthContext";
import { Input } from "@/components/ui/input";

/**
 * The admin token form. With no token saved: a password field and Save. With one saved: a quiet line saying so,
 * and Change and Clear. Callers place it (the Access page puts it in a dialog, and in the Rules section when rules
 * cannot load without it).
 */
export function AdminTokenPrompt({ onTokenSet, autoFocus }: { onTokenSet?: () => void; autoFocus?: boolean }) {
  const { adminToken, setAdminToken } = useAuth();
  const [inputToken, setInputToken] = useState("");
  const [editing, setEditing] = useState(false);
  const [hint, setHint] = useState<string | null>(null);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!inputToken.trim()) {
      setHint("Paste the token first.");
      return;
    }
    setAdminToken(inputToken.trim());
    setInputToken("");
    setEditing(false);
    setHint(null);
    onTokenSet?.();
  };

  const handleClear = () => {
    setAdminToken(null);
    setInputToken("");
    setEditing(false);
  };

  if (adminToken && !editing) {
    return (
      <div className="flex flex-wrap items-center gap-2 text-body text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="size-1.5 rounded-full bg-ok" />
          Admin token saved in this browser
        </span>
        <span className="ml-auto flex items-center gap-1">
          <button type="button" className="af-btn" data-size="sm" onClick={() => setEditing(true)}>
            Change
          </button>
          <button type="button" className="af-btn" data-size="sm" onClick={handleClear}>
            Clear
          </button>
        </span>
      </div>
    );
  }

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-1.5">
      <label htmlFor="admin-token" className="af-label">
        Admin token
      </label>
      <div className="flex flex-wrap items-center gap-2">
        <Input
          id="admin-token"
          type="password"
          autoComplete="off"
          value={inputToken}
          onChange={(e) => {
            setInputToken(e.target.value);
            if (hint) setHint(null);
          }}
          placeholder="Same value as on the server"
          className="h-8 min-w-0 flex-1"
          autoFocus={autoFocus || editing}
          aria-describedby={hint ? "admin-token-hint" : undefined}
        />
        {editing && (
          <button type="button" className="af-btn" data-size="sm" onClick={() => setEditing(false)}>
            Cancel
          </button>
        )}
        <button
          type="submit"
          className="af-btn"
          data-variant="primary"
          data-size="sm"
          aria-disabled={!inputToken.trim() || undefined}
        >
          Save
        </button>
      </div>
      {hint ? (
        <p id="admin-token-hint" role="status" className="m-0 text-meta text-muted-foreground">
          {hint}
        </p>
      ) : null}
    </form>
  );
}
