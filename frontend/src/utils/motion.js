// Motion only answers something the user just did, and none runs when the system asks for reduced motion.
export const reducedMotion = () => Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

/** Web Animations API wrapper: does nothing (returns null) under reduced motion or without element support. */
export function animate(el, keyframes, options) {
  if (!el?.animate || reducedMotion()) return null;
  return el.animate(keyframes, { easing: "cubic-bezier(0.2, 0.7, 0.2, 1)", fill: "none", ...options });
}
