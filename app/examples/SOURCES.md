# Demo examples

| File | Source | Licence | Why it is here |
| --- | --- | --- | --- |
| `unseen_concrete_cracked.jpg` | [Concrete cracked.jpg](https://commons.wikimedia.org/wiki/File:Concrete_cracked.jpg), John Harvey, Wikimedia Commons | Public domain | Unseen photo, not from the dataset: exposed-aggregate concrete with a branching crack |
| `unseen_retaining_wall.jpg` | [Detail of vertical crack in concrete retaining wall at Medway Park Sports Centre, Gillingham, Kent, England](https://commons.wikimedia.org/wiki/File:Detail_of_vertical_crack_in_concrete_retaining_wall_at_Medway_Park_Sports_Centre,_Gillingham,_Kent,_England.jpg), Sunolafjagtenben-hur, Wikimedia Commons | CC0 | Unseen photo with a busy scene (gravel, block joints, tree) |
| `test_328_failure.jpg` | Özgenel, Concrete Crack Segmentation Dataset, test image 328 | CC BY 4.0 | Failure case (#49): the worst test image, IoU 0.0505, decision "no action" |
| `dev_530_best.jpg` | Same dataset, development image 530 | CC BY 4.0 | Best development image, IoU 0.9351 |

The two unseen photos were resized so their long side is 1008 px. The two dataset photos
were resized to 1/4 scale (INTER_AREA), the working resolution of the evaluation, so the
demo gives almost exactly their evaluated results (328: crack area 0.0256 %, IoU 0.0505;
530: IoU 0.9355 on the stored copy against 0.9351 in the evaluation, because re-encoding
the 1/4-scale JPEG changes a few pixels). The demo does not use any image to choose settings.
