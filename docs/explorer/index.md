---
hide:
  - navigation
  - toc
---

# Explorer { .gx-sr }

Probe results and config checks of component combinations, by method. Each result comes
from a probe record or from a stored result of `grasppanda compose`.
`grasppanda explore --weights-dir <dir>` serves this page locally and runs a ported method
on a scene.
{ .gx-sr }

<div id="gp-explorer" class="gpx">
<noscript><p>The explorer requires JavaScript. The page
<a href="../advanced_guides/measured_combinations/">Measured combinations</a> lists the same
records.</p></noscript>
</div>
<link rel="stylesheet" href="explorer.css">
<script type="application/json" id="gp-explorer-data">
--8<-- "docs/explorer/explorer.json"
</script>
<script type="application/json" id="gp-explorer-contracts">
--8<-- "docs/explorer/explorer_contracts.json"
</script>
<script type="application/json" id="gp-explorer-learns">
--8<-- "docs/explorer/explorer_learns.json"
</script>
<script src="explorer_logic.js"></script>
<script src="explorer.js"></script>

## Notes { #notes .gx-faq }

??? note "Sources of the results"

    Each result belongs to the combination shown. A probe result is a record of
    [`grasppanda compose` and `grasppanda probe`](../user_guides/combinations.md). Without a
    record, the page shows the stored result of the config check with a dashed outline. The
    page stores config checks for single changes and for pairs of changes in two slots, and
    none for a stage together with a recipe option. Other selections show *No record* and the
    two commands that produce one. [Component combinations](../evidence/index.md) defines
    the levels.

??? note "Probe results and AP"

    --8<-- "docs/includes/caveat_probe.md"

    The page shows **no AP**. The *training check* trains a swap with a clean probe for
    longer, beside the component of the method, and compares the losses
    ([Component combinations](../evidence/index.md)).

??? note "Options of a method"

    A slot lists the options of `grasppanda compose <method config> --list <slot>` for the
    method. The [method page](../methods/index.md) shows the same list. HGGD reads an RGB-D
    image and has an image encoder in place of a scene encoder. Compare states this for each
    slot that HGGD lacks.

??? note "Local server"

    `grasppanda explore` serves this page from the installed package. It runs the config
    check of a selection of any number of slots and saves the selection as a config. It
    trains no model, and the probe stays a command. With
    `grasppanda explore --weights-dir <dir>`, the Run tab runs a method with a weights file
    on the example scene or on a depth image
    ([Inference](../user_guides/inference.md#run-in-the-browser)).
