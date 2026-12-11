# Text-Vision-Geography: Cross-Modal Spatial Semantic Retrieval for Descriptive Place Discovery (AAAI 2027)

**Our paper has just been accepted by AAAI 2027. We will release the complete code and data later.**

Existing geographic information retrieval (GIR) systems excel at retrieving specific points of interest (POIs) based on spatial keywords. However, many real-world search needs are exploratory: people describe their requirements based on visual appearance, ambience, and approximate locations, and expect to find matching places. We formalize this descriptive place discovery need as a cross-modal spatial semantic retrieval task that integrates text, vision, and geography. The diversity of place descriptions, visual homogeneity, orientation heterogeneity, and the cross-modal semantic gap make it difficult to align places with user intent. To support this study, we construct a large-scale dataset, StreetSem, comprising 465,360 places from the two cities of Beijing and Shanghai, along with images, coordinates, orientations, spatial context, and queries. We further propose CSSR, which constructs a spatially aware place representation and transforms the task into a joint optimization problem under three constraints: semantic consistency, geographic continuity, and orientation distinction. Compared with the strongest baseline, CSSR improves Recall@10 on the source-instance benchmark from 17.9428 to 24.4494, and nDCG@10 on the human-annotated graded-relevance benchmark from 0.3157 to 0.4750. In addition, CSSR achieves a Recall@50 of 25.3351 in zero-shot transfer from Beijing to Shanghai.

## Requirements
* python == 3.10
* numpy == 1.26.4
* pandas == 2.3.1
* pytorch == 2.7.1
* scikit-learn == 1.7.1
* tqdm == 4.67.1
* st-moe-pytorch == 0.1.8
* transformers == 4.56.2
* python-geohash == 0.8.5
* haversine == 2.9.0
* lmdb == 1.7.3
* faiss-gpu-cu12 == 1.11.0
