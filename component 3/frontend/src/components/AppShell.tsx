import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Database,
  Menu,
  Newspaper,
  X,
} from "lucide-react";

const navigation = [
  { to: "/datasets", label: "Datasets", icon: Database },
  { to: "/news", label: "News Feed", icon: Newspaper },
];

const pageNames: Record<string, string> = {
  "/": "Datasets",
  "/datasets": "Datasets",
  "/news": "News Feed",
  "/overview": "Research overview",
  "/analysis": "News analysis",
  "/results": "Analysis results",
  "/evidence": "Evidence explorer",
  "/chat": "AI research chat",
  "/feedback": "Share feedback",
};

export function AppShell() {
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();
  const title = pageNames[location.pathname] || "Research workspace";

  return (
    <div className="app-frame">
      {menuOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMenuOpen(false)} />}
      <aside className={`sidebar ${menuOpen ? "sidebar-open" : ""}`}>
        <div className="brand-lockup">
          <div className="brand-mark"><span>T</span><i /></div>
          <div><strong>TruthLens</strong><small>COMPONENT 3</small></div>
          <button className="icon-button sidebar-close" aria-label="Close navigation" onClick={() => setMenuOpen(false)}><X size={18} /></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <nav aria-label="Main navigation" className="main-navigation">
          {navigation.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              className={({ isActive }) => `nav-link ${isActive ? "nav-link-active" : ""}`}
              onClick={() => setMenuOpen(false)}
            >
              <Icon size={18} strokeWidth={1.8} />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-note">
            <div className="sidebar-note-icon"><Activity size={16} /></div>
            <div><strong>Research mode</strong><span>Evidence-grounded C3</span></div>
          </div>
          <div className="sidebar-version">TRUTHLENS RESEARCH PROJECT <span>v1.0</span></div>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMenuOpen(true)}><Menu size={20} /></button>
          <div className="topbar-title">{title}</div>
          <div className="topbar-context"><span className="status-led" /> C3 research workspace</div>
        </header>
        <main className="main-content"><Outlet /></main>
        <footer className="app-footer">
          <span><span className="footer-led" /> TruthLens C3</span>
          <span>Evidence-grounded research interface</span>
        </footer>
      </div>
    </div>
  );
}
