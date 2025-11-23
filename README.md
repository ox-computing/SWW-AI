# SWW-AI

## Introduction

SWW, or the Small World Web, reimagines the web by sending prompts instead of content.
It uses generative AI to turn the prompts into content on the user's device.



## Disclaimer

This repository includes code developed by Alexander Jackson (alexanderjamesjackson) as part of the SWW project.
The code is provided "as-is", and is not intended to be a comprehensive artefact.
This repository is not maintained.



## Structure

The repository is structured as follows:

* Client - scripts for running a generative client preforming content generation.
* model\_eval - scripts for evaluating different models.
* new\_protocol - other versions of the generative client and server explored during the development.
* results - contains raw data collected during experiments, arranged in subdirectories.
* Server - scripts for running a server providing webpages.
* singleusescripts - a variety of functions for analysing results
* utils - key scripts for content generation and scripts used to calculate performance metrics.
* Website - a template for an example site that is compatible with the server and client setup.



## License

This code is released under MIT license.



## Citation

When referencing this work, please use the following citation:

Noa Zilberman and Alex Jackson. "The Small World Web of AI". ACM HotNets 2025.

https://doi.org/10.1145/3772356.3772420

```
@inproceedings{zilberman2025sww,
author    = {Zilberman, Noa and Jackson, Alexander},
title     = {The Small World Web of AI},
year      = {2025},
url       = {https://doi.org/10.1145/3772356.3772420},
booktitle = {Proceedings of the 24th ACM Workshop on Hot Topics in Networks},
pages     = {42–50},
numpages  = {9},
series    = {HotNets '25}
}
```

## Acknowledgements
This work was partly funded by NSF CBET-UKRI EPSRC TECAN (EP/X040828/1).

