# 사진 출처

이 폴더의 사진은 Wikimedia Commons에서 받아 크기를 줄인 것입니다. 라이선스는
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)입니다.

| 파일 | 원본 | 작가 |
|---|---|---|
| `filter_lab/gyeongbokgung_pond.jpg` | [Gyeongbok Palace Lake.jpg](https://commons.wikimedia.org/wiki/File:Gyeongbok_Palace_Lake.jpg) | Huntsmanleader |

## `photo_classes/`

`photo_classes/`의 사진 150장은 사진 분류 예제(`s08_transfer`)를 바로 실행할 수 있도록 이미지 생성
모델로 만든 것입니다. 실제로 촬영한 사진이 아니며, 자유롭게 사용할 수 있습니다.

| 클래스 | 촬영 세션 (세션마다 10장) |
|---|---|
| `cup` | `cafe_evening`, `desk_morning`, `kitchen_night`, `office_afternoon`, `picnic_evening` |
| `plant` | `balcony_noon`, `desk_night`, `kitchen_morning`, `shelf_evening`, `window_morning` |
| `shoe` | `bed_morning`, `closet_evening`, `hallway_night`, `park_noon`, `street_afternoon` |

직접 찍은 사진으로 바꾸려면 같은 구조(`photo_classes/<클래스>/<세션>_<번호>.jpg`)로 넣으면 됩니다.
