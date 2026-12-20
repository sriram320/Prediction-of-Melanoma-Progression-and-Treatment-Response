// Motion only answers something the user just did, and none runs when the system asks for reduced motion.
import { useEffect } from "react";

export const reducedMotion = () => Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

/** Web Animations API wrapper: does nothing (returns null) under reduced motion or without element support. */
export function animate(el, keyframes, options) {
  if (!el?.animate || reducedMotion()) return null;
  return el.animate(keyframes, { easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "none", ...options });
}

/** Plays a short entrance on `ref` whenever `key` changes (a new result was opened), never on its own. */
export function useAppear(ref, key, keyframes = [{ transform: "scale(0.96)", opacity: 0.4 }, { transform: "none", opacity: 1 }], duration = 150) {
  useEffect(() => { animate(ref.current, keyframes, { duration }); }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
}
