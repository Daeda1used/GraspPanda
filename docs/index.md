---
template: home.html
title: GraspPanda
hide: [navigation, toc]
---

<div class="grid cards" markdown>

-   :material-download-outline: **[Installation](get_started/installation.md)**

    Requirements, installation from source and optional extras.

-   :material-console-line: **[Quick start](get_started/index.md)**

    Commands for inference, training, evaluation, reproduction and component replacement.

-   :material-chart-box-outline: **[Model zoo](model_zoo.md)**

    AP of the library methods on GraspNet-1Billion and GraspClutter6D.

-   :material-flask-outline: **[Reproductions](reproductions/index.md)**

    Scripts and result tables of published methods in seven task families.

-   :material-puzzle-outline: **[Components](slots/index.md)**

    Options of each slot of a detector, from scene encoders to post-processing.

-   :material-book-open-variant: **[Reference](components.md)**

    Registered classes, data contracts, operators and the Python API.

</div>

## Overview

--8<-- "docs/includes/home_overview.md"

## Supported methods

Each method links to its results on the page of its task family. A method in **bold** is also
implemented in the library and has a page under [Methods](methods/index.md).

--8<-- "docs/includes/home_methods.md"

## Benchmark

### GraspNet-1Billion

AP (%) on test seen / test similar / test novel of GraspNet-1Billion, RealSense camera.

--8<-- "docs/includes/home_graspnet1b.md"

Reported values are taken from the papers and the official repositories. Retrained values are
measured on models trained with the configs of the library. The [model zoo](model_zoo.md) lists
both collision-filter settings, Kinect results and results with released weights.

### Reproductions

--8<-- "docs/includes/home_reproductions.md"

Each reproduction has a `results.json` with the reported and the measured value of every
metric. The figure shows the difference between the two values for the headline metric of each
result entry. [Reproductions](reproductions/index.md) lists the result tables of each task
family.
