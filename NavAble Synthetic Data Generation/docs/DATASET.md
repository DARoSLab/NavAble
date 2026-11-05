# NavAble data resources

The public release is hosted at [NavAble/NeurIPS_2026_BLV](https://huggingface.co/datasets/NavAble/NeurIPS_2026_BLV).
Use the [shared data guide](../../docs/data.md) for real/curated/synthetic exports,
checkpoint label order, split handling, and reproduction scope. Asset downloads
and reconstruction instructions are in the [pipeline README](../README.md).

## Candidate public sources

The table below preserves the original source-discovery notes for BLV objects.
It is a candidate inventory, not a claim that every listed dataset or image was
included in NavAble. Detection-only, classification-only, duplicate, or
incompatible annotations require filtering; see the paper's curation appendix
and the public dataset card for the retained release.

| # | Project | Items | Type | URL | Classes |
|---|---------|-------|------|-----|---------|
| 1 | Elevator Buttons - Original Version (unlimited-robotics) | 2002 | detect | [link](https://universe.roboflow.com/unlimited-robotics/elevator-buttons-original-version) | Elevator Button, Door button, Push button |
| 2 | Elevator Buttons (elevatordataset) | 2019 | detect | [link](https://universe.roboflow.com/elevatordataset/elevator-buttons-bdt8h) | Elevator Button, Door button, Push button |
| 3 | open elevator (elevator-0iq4p) | 205 | detect | [link](https://universe.roboflow.com/elevator-0iq4p/open-elevator) | Elevator, Door |
| 4 | Elevator_Buttons (SeniorDesign) | 34 | detect | [link](https://universe.roboflow.com/seniordesign-6mvd2/elevator_buttons) | Elevator Button, Door button, Push button |
| 5 | Elevator buttons (elevator-buttons) | 55 | detect | [link](https://universe.roboflow.com/elevator-buttons/elevator-buttons-unhwb) | Elevator Button, Door button, Push button |
| 6 | pedestrian lights (FYP Crossing Roads) | 626 | detect | [link](https://universe.roboflow.com/fyp-crossing-roads/pedestrian-lights-0bbig) | Pedestrian signal, Traffic-signal |
| 7 | Traffic Signs Dataset (Linköping Univ.) | 20000+ | detect | [link](https://www.cvl.isy.liu.se/research/datasets/traffic-signs-dataset/) | Cross-walk |
| 8 | DeepDoors2 (DeepDoors2) | 6000 | seg | [link](https://datasetninja.com/deep-doors2) | Door |
| 9 | yolov8-crosswalk-detection (tcc-xn3st) | 1049 | detect | [link](https://universe.roboflow.com/tcc-xn3st/yolov8-crosswalk-detection) | Cross-walk |
| 10 | LISA Traffic Light (LISA-Traffic-Light) | 43016 | detect | [link](https://datasetninja.com/lisa-traffic-light) | Traffic-signal |
| 11 | pedestrian Traffic Light (ono-gedd7) | 926 | detect | [link](https://universe.roboflow.com/ono-gedd7/pedestrian-traffic-light-puf4a) | Pedestrian signal, Traffic-signal |
| 12 | Pedestrian Traffic Lights detection (Mendeley) | 809 | cls | [link](https://data.mendeley.com/datasets/9tm59d3nsn/1) | Pedestrian signal, Traffic-signal |
| 13 | Bus Stop Detection (Testing-meesi) | 470 | detect | [link](https://universe.roboflow.com/testing-meesi/bus-stop-detection-cjrim) | Bus-stop, Bus-stop sign stand, Cross-walk, Traffic-signal, Pedestrian signal |
| 14 | Bus Stop Detection (Univ. of Hong Kong) | 544 | detect | [link](https://universe.roboflow.com/the-university-of-hong-kong-zsdbj/bus-stop-detection) | Bus-stop, Bus-stop sign stand |
| 15 | Argoverse-HD (Argoverse-HD) | 66953 | detect | [link](https://datasetninja.com/argoverse-hd) | Traffic-signal |
| 16 | elevator-button (elevatornumber) | 79 | detect | [link](https://universe.roboflow.com/elevatornumber/elevator-button-jvh8p) | Elevator Button, Door button, Push button |
| 17 | Elevator Button Recognition (Sun Moon University) | 1600 | detect | [link](https://universe.roboflow.com/sun-moon-university/elevator-button-recognition) | Elevator Button, Door button, Push button |
| 18 | FPVCrosswalk2025 (Mendeley) | 3300 | seg | [link](https://data.mendeley.com/datasets/mcr2jwk5bp/1) | Cross-walk |
| 19 | town-samedata | 787 | detect | [link](https://universe.roboflow.com/test2-hopj9/town-samedata) | Elevator, Door, Cross-walk, Pedestrian signal, Bus-stop, Traffic-signal |
| 20 | door-button | 3809 | detect | [link](https://universe.roboflow.com/prithvi-tm/door-button) | Door button |
| 21 | elevator-buttons | 363 | detect | [link](https://universe.roboflow.com/school-xaqzz/elevator-buttons-5muuc) | Elevator Button |
| 22 | elevator button detection | 921 | detect | [link](https://universe.roboflow.com/school-3rzal/elevator-button-detection-miikd) | Elevator Button |
| 23 | DA2 | 2400 | detect | [link](https://universe.roboflow.com/odpredatrian/da2-fl9qe) | Cross-walk, Elevator |
| 24 | blind | 1880 | detect | [link](https://universe.roboflow.com/yolontut/blind) | Cross-walk |
| 25 | Quicc Testt | 37 | detect | [link](https://universe.roboflow.com/cardiff-university/quicc-testt) | Door button |
| 26 | Road segmentation | 7500 | seg | [link](https://universe.roboflow.com/object-detection-yy9t1/road-segmentation-olxqu) | Cross-walk, Traffic-signal |
| 27 | Cityscapes-external-v1 | 2650 | seg | [link](https://universe.roboflow.com/polesdataset/cityscapes-external-v1) | Traffic-signal |
| 28 | N_O_1 | 9900 | detect | [link](https://universe.roboflow.com/dice-6h29i/n_o_1) | Cross-walk, Traffic-signal |
| 29 | object detection | 9990 | detect | [link](https://universe.roboflow.com/sign-boards/object-detection-5zcsg) | Cross-walk, Traffic-signal |
| 30 | pedestrian-signal-lights | 13049 | detect | [link](https://universe.roboflow.com/pedestrian-traffic-signal/pedestrian-signal-lights-d2upo/dataset/2) | Pedestrian signal |
| 31 | ped-push-button | 781 | detect | [link](https://universe.roboflow.com/garbage-y0auo/ped-push-button/dataset/1) | Push button |
| 32 | bus stop case | 744 | detect | [link](https://universe.roboflow.com/summer-2025/bus-stop-case) | Bus-stop |
| 33 | BUTTON DATASET (OCR-RCNN) | 3718 | detect | [link](https://github.com/zhudelong/elevator_button_recognition) | Elevator Button |
| 34 | blindpeople | 2440 | detect | [link](https://universe.roboflow.com/yolov4-zrnkl/blindpeople) | Cross-walk, Bus-stop sign stand, Traffic-signal |
| 35 | door-detection | 297 | detect | [link](https://universe.roboflow.com/door-object-detection/door-detection-26wc3) | Door |
| 36 | Open & Closed door Detection | 240 | cls | [link](https://universe.roboflow.com/open-closed-doors-detection/open-closed-door-detection) | Door |
| 37 | door-detection | 1993 | detect | [link](https://universe.roboflow.com/nathaly-espinoza/door-detection-zqt59) | Door |
| 38 | door_project | 129 | seg | [link](https://universe.roboflow.com/sbu/door_project) | Door |
| 39 | Pedestrian-crossing | 1490 | seg | [link](https://universe.roboflow.com/avrorav/pedestrian-crossing-2) | Cross-walk |
| 40 | BLV-Road-Nav-Accessibility (Shohan29531) | 21 videos | detect | [link](https://github.com/Shohan29531/BLV-Road-Nav-Accessibility) | 90 accessibility objects |
