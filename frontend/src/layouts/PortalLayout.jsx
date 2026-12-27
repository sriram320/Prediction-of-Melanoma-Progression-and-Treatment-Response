import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import { ROLE_LABELS } from "../auth/roles.js";
import Icon from "../components/Icon.jsx";
import Logo from "../components/Logo.jsx";
import ModelStatusBanner from "../components/ModelStatusBanner.jsx";

// Navigation per role.
const NAV = {
  super_admin: [
    { to: "/admin", label: "Hospitals", icon: "hospital", end: true },
    { to: "/admin/fairness", label: "Fairness report", icon: "scale" },
    { to: "/admin/audit", label: "Audit log", icon: "audit" },
    { to: "/admin/account", label: "My account", icon: "user" },
  ],
  hospital_admin: [
    { to: "/hospital", label: "Dashboard", icon: "dashboard", end: true },
    { to: "/hospital/staff", label: "Staff", icon: "users" },
    { to: "/hospital/patients", label: "Patients", icon: "patients" },
    { to: "/hospital/reports", label: "Reports", icon: "report" },
    { to: "/hospital/quick-check", label: "Quick check", icon: "eye" },
    { to: "/hospital/body-scan", label: "3D body scan lesion", icon: "lesion" },
    { to: "/hospital/treatment-response", label: "Treatment response", icon: "chart" },
    { to: "/hospital/fairness", label: "Fairness report", icon: "scale" },
    { to: "/hospital/audit", label: "Audit log", icon: "audit" },
    { to: "/hospital/account", label: "My account", icon: "user" },
  ],
  doctor: [
    { to: "/doctor", label: "Worklist", icon: "clipboard", end: true },
    { to: "/doctor/patients", label: "Patients", icon: "patients" },
    { to: "/doctor/reports", label: "Reports", icon: "report" },
    { to: "/doctor/quick-check", label: "Quick check", icon: "eye" },
    { to: "/doctor/body-scan", label: "3D body scan lesion", icon: "lesion" },
    { to: "/doctor/treatment-response", label: "Treatment response", icon: "chart" },
    { to: "/doctor/fairness", label: "Fairness report", icon: "scale" },
    { to: "/doctor/account", label: "My account", icon: "user" },
  ],
  technician: [
    { to: "/technician/patients", label: "Patients", icon: "patients" },
    { to: "/technician/jobs", label: "Analysis jobs", icon: "activity" },
    { to: "/technician/account", label: "My account", icon: "user" },
  ],
  patient: [
    { to: "/patient", label: "Overview", icon: "dashboard", end: true },
    { to: "/patient/lesions", label: "My scans", icon: "lesion" },
    { to: "/patient/documents", label: "Documents", icon: "document" },
    { to: "/patient/reports", label: "Reports", icon: "report" },
    { to: "/patient/account", label: "My account", icon: "user" },
  ],
};

const PORTAL_NAME = {
  super_admin: "Platform console",
  hospital_admin: "Hospital admin",
  doctor: "Clinician portal",
  technician: "Technician portal",
  patient: "Patient portal",
};

export default function PortalLayout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [navOpen, setNavOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);

  useEffect(() => setNavOpen(false), [location.pathname]);

  const items = NAV[user.role] || [];
  const loginPath = user.role === "patient" ? "/patient/login" : user.role === "super_admin" ? "/admin/login" : "/hospital/login";

  async function handleLogout() {
    setSigningOut(true);
    try {
      await logout();
    } finally {
      navigate(loginPath, { replace: true });
    }
  }

  return (
    <div className={`portal ${navOpen ? "is-nav-open" : ""}`}>
      <aside className="sidebar" aria-label="Main navigation">
        <div className="sidebar__brand"><Logo to={items[0]?.to || "/"} id="sidebar-brand-link" /></div>
        <div className="sidebar__portal">{PORTAL_NAME[user.role]}</div>
        <nav className="nav">
          {items.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end} className="nav__link"
              id={`nav-${item.to.replaceAll("/", "-").replace(/^-/, "")}`}>
              <Icon name={item.icon} />
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar__user">
          <div className="sidebar__user-name">{user.full_name}</div>
          <div className="sidebar__user-meta">
            {ROLE_LABELS[user.role]}{user.hospital ? `, ${user.hospital.code}` : ""}
          </div>
          <button type="button" className="btn btn--ghost btn--sm btn--block" style={{ marginTop: 10 }}
            onClick={handleLogout} disabled={signingOut} id="sidebar-logout-btn">
            <Icon name="logout" size={15} /> Sign out
          </button>
        </div>
      </aside>

      <div className="main">
        <div className="mobile-bar">
          <Logo to={items[0]?.to || "/"} id="mobile-brand-link" />
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => setNavOpen((v) => !v)}
            aria-expanded={navOpen} aria-label="Toggle navigation" id="mobile-nav-toggle">
            <Icon name={navOpen ? "close" : "menu"} />
          </button>
        </div>
        <ModelStatusBanner />
        <main className="main__content" key={location.pathname}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}
