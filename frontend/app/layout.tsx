import type { Metadata } from "next";
import { Session } from "@/lib/session";
import { Sidebar } from "./sidebar";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Segment Studio", template: "%s · Segment Studio" },
  description: "Explore customer segments with K-Means.",
};
export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>
        <Session>
          <div className="shell">
            <Sidebar />
            <div className="work">
              <main id="main-content" tabIndex={-1}>
                {children}
              </main>
              <footer>
                Developed by Hanan, Dilber, Dana, Abhayanth and Arya · IML
                Project
              </footer>
            </div>
          </div>
        </Session>
      </body>
    </html>
  );
}
