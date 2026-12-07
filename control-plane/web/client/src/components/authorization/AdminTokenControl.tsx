import { KeyRound } from "lucide-react";
import { AdminTokenPrompt } from "@/components/AdminTokenPrompt";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";

export type AdminAccess = "open" | "token-required" | "unauthorized" | "unavailable" | string | undefined;

/**
 * The admin token lives in the page header, not in a band above the content: most visits only read. The button
 * says the state ("Admin token" with a green dot when saved, "Add Admin Token" when the server needs one and the
 * browser has none) and opens a small dialog with the form.
 */
export function AdminTokenButton({
  access,
  saved,
  onOpen,
}: {
  access: AdminAccess;
  saved: boolean;
  onOpen: () => void;
}) {
  const required = access === "token-required";
  if (!required && !saved) return null;
  if (required && !saved) {
    return (
      <button type="button" className="af-btn" data-variant="quiet" onClick={onOpen}>
        <KeyRound aria-hidden />
        Add Admin Token
      </button>
    );
  }
  return (
    <button type="button" className="af-btn" onClick={onOpen} aria-label="Admin token saved in this browser. Change or clear it">
      <span aria-hidden className="size-1.5 rounded-full bg-ok" />
      Admin token
    </button>
  );
}

export function AdminTokenDialog({
  open,
  onOpenChange,
  access,
  reason,
  onTokenSet,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  access: AdminAccess;
  /** Why the dialog opened, when an action needs the token ("Approving payments needs the admin token."). */
  reason?: string | null;
  onTokenSet: () => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-md">
        <DialogHeader>
          <DialogTitle>Admin token</DialogTitle>
          <DialogDescription>
            {reason ? `${reason} ` : ""}
            {access === "open"
              ? "This server doesn't ask for one, so a saved token isn't needed and can be cleared."
              : "Approving agents and changing rules need the server's admin token. It's kept in this browser only."}
          </DialogDescription>
        </DialogHeader>
        <AdminTokenPrompt
          autoFocus
          onTokenSet={() => {
            onTokenSet();
            onOpenChange(false);
          }}
        />
        <p className="m-0 text-meta text-muted-foreground">
          Set on the server as <code className="font-mono">AGENTFIELD_AUTHORIZATION_ADMIN_TOKEN</code> or{" "}
          <code className="font-mono">admin_token</code>. Sent as <code className="font-mono">X-Admin-Token</code>.
        </p>
      </DialogContent>
    </Dialog>
  );
}
