import { DIFFERENCE_TEXT, DIFFERENCE_TITLE, markedShare, NO_DIFFERENCE_MAP } from "../utils/difference.js";
import SecureImage from "./SecureImage.jsx";

/** The first and the latest photo side by side with the changed areas marked, or the reason why there is no map. */
export default function DifferenceMap({ explanation, id }) {
  const reason = NO_DIFFERENCE_MAP[explanation?.difference_map_missing];
  if (!explanation?.difference_map_file_id && !reason) return null;
  return (
    <section className="difference-map" id={id} aria-label="Difference map">
      <h3 className="analysis-panel__h">{reason ? "Difference map" : DIFFERENCE_TITLE}</h3>
      {reason ? <p>{reason}</p> : (
        <figure className="difference-map__figure">
          <SecureImage fileId={explanation.difference_map_file_id} full className="difference-map__img"
            alt="First and latest photo of the lesion side by side, with yellow lines around the areas whose colour differs" />
          <figcaption className="viewer__caption">{DIFFERENCE_TEXT} {markedShare(explanation.difference_map_share)}</figcaption>
        </figure>
      )}
    </section>
  );
}
