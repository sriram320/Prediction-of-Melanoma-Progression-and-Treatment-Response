import { Link } from "react-router-dom";

export function LogoMark({ size = 28 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="10.5" fill="none" stroke="#1F2421" strokeWidth="2" strokeDasharray="3 2.4" />
      <circle cx="16" cy="16" r="5.5" fill="#5E6B55" />
    </svg>
  );
}

export default function Logo({ to = "/", id = "brand-home-link" }) {
  return (
    <Link to={to} className="brand" id={id} aria-label="MelanoTrack home">
      <LogoMark />
      <span className="brand__name">MelanoTrack</span>
    </Link>
  );
}
