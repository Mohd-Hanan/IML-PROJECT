"use client";
import { useSession } from "@/lib/session";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  ChartNoAxesCombined,
  Database,
  House,
  ScanLine,
  ShieldCheck,
  Target,
} from "lucide-react";

const links = [
  { path: "/", label: "Home", icon: House },
  { path: "/dataset", label: "Dataset", icon: Database },
  { path: "/results", label: "Results", icon: ChartNoAxesCombined },
  { path: "/predict", label: "Predict", icon: Target },
];
export function Sidebar() {
  const pathname = usePathname();
  const { ready, setRun } = useSession();
  return (
    <aside>
      <Link href="/" className="brand">
        <span className="mark">
          <ScanLine />
        </span>
        Segment Studio
      </Link>
      <nav aria-label="Workspace">
        {links.map(({ path, label, icon: Icon }) => (
          <Link
            key={path}
            href={path}
            onClick={() => {
              if (path === "/results" && ready) setRun(true);
            }}
            aria-current={path === pathname ? "page" : undefined}
          >
            <Icon size={18} />
            {label}
          </Link>
        ))}
      </nav>
      <div className="privacy">
        <ShieldCheck size={18} />
        <div>
          <strong>Private session</strong>
          <p>Uploaded data stays in memory and clears on refresh.</p>
        </div>
      </div>
    </aside>
  );
}
