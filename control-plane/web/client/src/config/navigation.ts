import {
  Activity,
  LayoutDashboard,
  Play,
  ScrollText,
  Server,
  FlaskConical,
  Settings,
  KeyRound,
  FileCheck2,
  BookOpen,
  Github,
  Webhook,
  Plug,
  Network,
  type LucideIcon,
  Split,
} from "lucide-react";

export type ResourceLinkItem = {
  title: string;
  icon: LucideIcon;
  href: string;
};

export type NavLeaf = {
  title: string;
  icon: LucideIcon;
  path: string;
};

export type NavBranch = {
  title: string;
  icon: LucideIcon;
  /** Nested children. The branch button itself toggles the section open. */
  children: NavLeaf[];
};

export type NavItem = NavLeaf | NavBranch;

export type NavGroup = {
  label: string;
  items: NavItem[];
};

export function isNavBranch(item: NavItem): item is NavBranch {
  return (item as NavBranch).children !== undefined;
}

/** The developer side, grouped by job: watch what runs, build what runs, secure who may call what. */
export const navigation: NavGroup[] = [
  {
    label: "Watch",
    items: [
      { title: "Dashboard", icon: LayoutDashboard, path: "/dashboard" },
      { title: "Runs", icon: Play, path: "/runs" },
      { title: "Logs", icon: ScrollText, path: "/logs" },
    ],
  },
  {
    label: "Build",
    items: [
      { title: "Agent nodes", icon: Server, path: "/agents" },
      { title: "Routes", icon: Split, path: "/routes" },
      { title: "Playground", icon: FlaskConical, path: "/playground" },
      { title: "Discovery", icon: Network, path: "/discovery" },
      {
        title: "Triggers",
        icon: Webhook,
        children: [
          { title: "Integrations", icon: Plug, path: "/integrations" },
          { title: "Active", icon: Activity, path: "/triggers" },
        ],
      },
    ],
  },
  {
    label: "Secure",
    items: [
      { title: "Access management", icon: KeyRound, path: "/access" },
      { title: "Provenance", icon: FileCheck2, path: "/verify" },
      { title: "Settings", icon: Settings, path: "/settings" },
    ],
  },
];

/** External links shown below Platform nav (opens in new tab). */
export const resourceLinks: ResourceLinkItem[] = [
  {
    title: "Docs",
    icon: BookOpen,
    href: "https://agentfield.ai/docs",
  },
  {
    title: "GitHub",
    icon: Github,
    href: "https://github.com/Agent-Field/agentfield/",
  },
];
