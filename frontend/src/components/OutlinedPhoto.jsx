import { forwardRef, useEffect, useState } from "react";
import { outlineFromUrl } from "../utils/outline.js";

/** A photo with the model's lesion outline drawn over it. Without a mask (or if it fails to load) only the photo shows. */
const OutlinedPhoto = forwardRef(function OutlinedPhoto({ src, maskSrc, showOutline = true, alt, className = "" }, ref) {
  const [outline, setOutline] = useState(null);

  useEffect(() => {
    setOutline(null);
    if (!maskSrc) return undefined;
    let alive = true;
    outlineFromUrl(maskSrc).then((url) => alive && setOutline(url), () => {});
    return () => { alive = false; };
  }, [maskSrc]);

  if (!src) return null;
  return (
    <div className={`outlined ${className}`} ref={ref}>
      <img src={src} alt={alt} className="outlined__photo" draggable={false} />
      {showOutline && outline && <img src={outline} alt="" aria-hidden="true" className="outlined__line" draggable={false} />}
    </div>
  );
});

export default OutlinedPhoto;
