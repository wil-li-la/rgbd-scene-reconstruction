# 用彩色與深度影像重建室內 3D 地圖

輸入一串彩色加深度影像，算出相機走過的路線，並把每一張拼成一份 3D 地圖。程式不使用里程計（從輪子推算的移動量），也不用真實位置來估計；二樓的最後做法另外用到一個已知條件：每次拍攝之間最多移動多少。

![一樓的重建地圖俯視圖，紅線是估計路線，黑線是真實路線。左圖體素 0.05 m，紅線後半段偏離黑線；右圖體素 0.08 m，兩條線幾乎重疊。](images/floor1_voxel_before_after.jpg)

| 場景 | 起點做法 | 改進後 | 改了什麼 |
|---|---|---|---|
| 一樓，191 張 | 平均位置誤差 0.197 m | **0.095 m** | 體素（把點雲變稀的格子）從 0.05 m 改成 0.08 m |
| 二樓，545 張，路線長 31.3 m | 1.687 m | **0.419 m** | 自己寫的彩色 ICP，加上每一步的移動上限 |
| 二樓，去掉深度缺太多的影像，剩 441 張 | 1.363 m | **0.299 m** | 同上 |

起點做法是 Open3D 內建的 ICP。即使是 0.299 m 那一次，二樓最後一張的誤差仍約 1.2 m，最後一個房間明顯歪掉，所以這還不是可以直接拿去導航的地圖。

**In English.** This project turns a sequence of RGB-D images into a camera path and a 3D map by registering each frame to the previous one (FPFH features, RANSAC, then ICP). I wrote the back-projection, the pipeline, the evaluation and a coloured ICP with a motion limit. On the second floor of a simulated Replica apartment, the mean position error over the same 545 frames went from 1.687 m with Open3D's point-to-plane ICP to 0.419 m. Dropping frames with too much missing depth brought it to 0.299 m over 441 frames. There is no loop closure, so drift remains: even in that best run the last frame is about 1.2 m off. It started as a course assignment; the course's starter code and data are not included.

## 我做了什麼

這是陽明交大 Physical AI 課程（TAICA，2026 秋季）的作業。

- **我完成的部分**：深度影像轉點雲、相鄰影像對位、路線串接、誤差計算、彩色 ICP、二樓的拍攝規則，以及每次失敗的分析。
- **課程提供、這裡沒有放的部分**：模擬器程式、命令列工具、實驗紀錄格式、函式骨架與說明、一樓的影像。對位流程（FPFH、RANSAC、ICP）和評分方式也是作業指定的。
- **AI 的角色**：二樓的按鍵路線由 AI 助理 Claude 用 `tools/capture_by_rules.py` 依我的規則規劃，每一張拍攝畫面我都看過。這個公開版也由 Claude 協助整理：把我的程式從課程骨架中獨立出來，並加上合成房間、測試和核對程式。

## 怎麼運作

```mermaid
flowchart LR
  A["彩色 + 深度影像"] --> B["轉成點雲<br>並變稀"]
  B --> C["RANSAC<br>找粗略位置"]
  C --> D["ICP<br>細修"]
  D --> E{"移動超過<br>拍攝上限?"}
  E -- 否 --> F["接到路線和地圖"]
  E -- 是 --> G["改從「沒有移動」<br>重做 ICP"]
  G --> F
```

- **RANSAC**：用每個點周圍的形狀特徵（FPFH）配對，不需要事先知道相機怎麼動。
- **ICP**：反覆把每個點配到最近的點，再算出一個小移動讓兩份點雲更貼近。
- **彩色 ICP**（`coloured_icp.py`）：除了形狀，也比對顏色。做法來自 Park 等人 2017 年的論文，用 NumPy 和 SciPy 寫成，沒有呼叫 Open3D 的 ICP。
- **移動上限**：我拍攝時每次最多走 0.4 m、轉 18 度，所以超過 0.45 m 或 20 度的結果就不採用原本的起點。流程圖右側這一步只有彩色 ICP 有。

## 主要發現：貼合程度高，不代表位置正確

ICP 會回報「貼合率」：有多少點在另一張找到夠近的配對。二樓第 7 到第 8 張，相機面對一面平牆原地轉了 18 度：

| 第 7 → 8 張的結果 | 估計移動 | 貼合率 |
|---|---|---|
| 從 RANSAC 起點算出的錯誤結果 | 0.59 m，20.7 度 | 0.972 |
| 從「沒有移動」算出的結果 | 0.005 m，17.8 度 | 0.709 |
| 真實位置 | 0 m，18 度 | 0.707 |

轉動之後約三分之一是新看到的牆，正確答案的貼合率本來就低。錯誤結果沿著牆滑動，反而每個點都找得到配對。所以我改用拍攝時的移動上限來判斷，不再用貼合率挑。

下表是同樣 545 張影像的結果，可以看出每一步各貢獻多少：

| 二樓，545 張，體素 0.05 m | 平均誤差 | 執行時間 |
|---|---|---|
| Open3D ICP（只看形狀） | 1.687 m | 368 秒 |
| 自己的彩色 ICP | 1.496 m | 425 秒 |
| 加上移動上限，但仍要求貼合率不能變差 | 1.133 m | 425 秒 |
| 加上移動上限，不看貼合率 | 0.419 m | 425 秒 |

進步主要來自移動上限，不是彩色 ICP 本身。這個上限也可以接在 Open3D 的 ICP 後面，但我沒有做這組比較。實驗紀錄還提到，Open3D 自己的彩色 ICP 在單獨測試時修好了第 7 → 8 張和第 8 → 9 張，我的版本不加上限時只修好後者。

## 失敗的地方

- **移動上限也會選錯。** 第 394 → 395 張真正移動了 0.40 m、12 度。加上不看貼合率的上限後，這一對的貼合率從 1.000 掉到 0.385，結果差了 0.39 m、13 度。從數字看，ICP 很可能停在「沒有移動」附近。程式只檢查移動有沒有超過上限，不會發現這種錯誤。
- **丟掉品質差的影像可能更糟。** 一樓丟掉 7 張深度雜訊多的影像後，誤差從 0.197 m 變成 4.416 m，因為剩下的相鄰影像要跨過 50 度的轉彎，重疊太少。
- **拍攝方式影響很大。** 二樓一開始的兩條路線誤差是 9.173 m 和 4.548 m，主要是靠近平牆時 RANSAC 把方向轉錯 90 到 180 度。我因此訂了拍攝規則重新拍攝，例如畫面裡要有大型家具、不要貼近牆、每次移動不超過 0.4 m 或 18 度。新影像用同樣的做法是 1.687 m。三條路線不同，所以只能當參考。
- **誤差會一路累積。** 每張只跟前一張對位，沒有「回到走過的地方就修正」的機制（迴環檢測）。一次錯誤會留在後面每一張。

![二樓 0.299 m 那一次的路線與誤差。左圖黑線是真實路線，紅線是估計路線，兩者到上方房間後分開。右圖的誤差在第 395 張跳高約 0.35 m，最後升到約 1.2 m。](images/floor2_path_and_error.jpg)

![二樓地圖的前後比較。左圖是起點做法，房間疊在一起；右圖是最後做法，大部分房間分開了，但左側的房間仍有明顯偏移和旋轉。](images/floor2_map_before_after.jpg)

## 誤差怎麼量

- 誤差是**相機位置**的平均距離，在第一張影像的相機座標系裡計算。只有第一張對齊，之後不做任何平移、旋轉或縮放去貼近真實路線。論文常用的 ATE 會先做整體對齊，所以數字不能直接比較。
- 只量位置，沒有另外量角度誤差，也沒有量地圖表面的準確度。
- 去掉部分影像的結果只平均留下的影像，所以 0.299 m 和 1.687 m 不是同一批影像的比較。同一批影像是 1.687 m 對 0.419 m。
- 真實路線沒有輸入到估計程式。但要用哪個體素大小、要不要加移動上限，是看過這兩段影像的誤差後才決定的，沒有用另一個場景驗證。
- 體素大小的影響不是固定的：0.08 m 讓一樓變好；二樓第一次拍攝的影像用 0.08 m 則從 4.548 m 變成 4.647 m。

## 執行

需要 Python 3.11。不需要 GPU，也不需要下載資料：

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python check_results.py                       # 從 results/ 重算上面的統計
python -m pytest                              # 5 個測試，約 1 分鐘
python make_synthetic_room.py /tmp/room       # 產生一個假的房間，48 張影像
python run.py /tmp/room --icp open3d
python run.py /tmp/room --icp coloured --plot path.png --map map.ply
```

在這個假房間裡，路線長 7.4 m，每次約 28 秒（Apple 晶片 Mac）：

| 做法 | 平均誤差 |
|---|---|
| `--icp open3d` | 2.468 m |
| `--icp coloured --no-motion-limit` | 2.451 m |
| `--icp coloured --no-colour`（只看形狀，保留上限） | 0.420 m |
| `--icp coloured` | 0.058 m |

假房間沒有雜訊，也是為了示範而做的，只能說明程式可以跑、兩個部分都有作用，不能代表真實場景。

`run.py` 也能讀自己的影像，資料夾格式寫在 `reconstruction.py` 開頭。

| 檔案 | 內容 |
|---|---|
| `reconstruction.py` | 影像轉點雲、對位、串接、誤差計算 |
| `coloured_icp.py` | 彩色 ICP 與移動上限 |
| `results/` | 每次實驗的誤差與實驗前寫下的預測、每張影像的點數、每一對的貼合率、二樓的真實路線。名稱 `ff` 是一樓，`sf` 是二樓 |
| `tools/` | 二樓的拍攝規劃與地板覆蓋率。需要[課程的 repo](https://github.com/HCIS-Lab/physicalai26-hw)和 Replica 場景，請放到它的 `hw1/tools/` 執行 |

## 限制

- 原始影像沒有放進來，所以 `check_results.py` 只能核對統計，不能重算 0.095 m 或 0.299 m。整理後的程式和原本繳交的程式，在合成房間上用 8 組設定比過，每一對的位姿完全相同。
- 執行時間來自原本的報告，沒有記錄機器型號。二樓約每張 0.7 到 0.8 秒，不是即時。
- 只測過一間模擬公寓的兩層樓，沒有用過真實相機。
- 我對結果的預測並不準：第一次執行前寫下的 13 個預測，只有 2 個落在預測範圍內。
- `tools/` 的兩支程式在整理時沒有重新執行。
- Open3D 的版本會影響結果能不能重現：0.20 版每次跑的 ICP 結果有微小差異，0.18 版單執行緒時完全一致。

## 來源

- 場景：[Replica Dataset](https://github.com/facebookresearch/Replica-Dataset) 的 apartment_0（Straub 等人，2019）。授權限於非商業的研究與教育用途。這裡不提供資料，圖中的地圖是由該場景的影像重建。
- 模擬器：[Habitat-Sim](https://github.com/facebookresearch/habitat-sim)。
- 作業與起始程式：[HCIS-Lab/physicalai26-hw](https://github.com/HCIS-Lab/physicalai26-hw)，陽明交大 Human-centered Intelligent System Lab。
- 彩色 ICP：Park, Zhou, Koltun, "Colored Point Cloud Registration Revisited", ICCV 2017。
- 粗略對位與比較用的 ICP：[Open3D](https://www.open3d.org/)。
