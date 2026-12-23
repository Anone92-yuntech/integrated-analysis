# 影片表情與行為整合分析

整合 `attention`、`DAN`、`medispipe_final`，以同一條 YOLOX → 官方 OC-SORT → 選定人物流程，分析同一人的玩具互動、表情、搖頭、雙手水平搖晃、疑似趴桌及離開座位區。三個來源專案保留；影片直接唯讀取用，不需複製。

**趴桌判定：**以 YOLO 的 `basic` 類別為拼圖板參考。有偵測就使用當幀的框上緣，同幀有多個 `basic` 則選面積最大者。漏檢時沿用本片最近一次的 `basic` 框，直到再次偵測到。可靠頭部點與參考線的垂直距離在固定肩寬的 35% 以內，連續滿 1 秒即標記當前 5 秒窗口。

**2026-11-09 規則更新：**搖頭改 0.5 秒中性觀察／±0.15／間隔 0.15 秒；手部改水平單向跨度；離座改純低 IoU 連續 2 秒；座位更新改區間 5 秒並要求完整最近 10 秒平均資料。完整數值、設定鍵與 CSV 說明見 [RULES.md](RULES.md)。

**2026-11-11 座位覆蓋率：**在座／離座使用 `intersection(person,seat)/area(seat)`，恰好 50% 在座，展臂增大人物框不會因聯集面積變大而降低此比例。設定鍵 `seat_coverage_threshold`／`--seat-coverage-threshold` 預設 0.5，舊 `seat_iou_threshold`／`--seat-iou-threshold` 作相容別名，現代表覆蓋率門檻。座位自動更新依然使用原 IoU 50%～70%／5秒及最近10秒框平均，兩種比例分開紀錄。

**離座確認時間：**座位覆蓋率連續低於 0.5 滿 1 秒即確認離座。可用 `seat_departure_seconds`／`--seat-departure-seconds` 設定。CSV 窗口仍須累積至少 5 個確認影格。

**2026-11-10 座位失效條件：**當目標真實人物框與有效目標骨架同時失效，連續嚴格超過 1.5 秒時，自動取消目前座位。任一訊號恢復就中斷失效計時；自動重選人物不會洗掉連續失效時間。恢復後以全新的穩定人物框重新進行 10 秒自動選座，不沿用取消前樣本，也不開啟 C 的手動倒數。

## 啟動

桌面介面請啟動 [integrated_analysis_ui/run_ui.cmd](integrated_analysis_ui/run_ui.cmd)。可單部預覽、批次無預覽處理或回放複查。分析完成後會在同名影片資料夾輸出 CSV 及動機、壓力的 TXT 摘要。操作說明見 [桌面介面 README](integrated_analysis_ui/README.md)。

先依下方「環境安裝」建立 `.venv`，執行 `fetch_models.py` 取得六個模型。最新版桌面介面由 **`integrated_analysis_ui/run_ui.cmd`** 啟動，預設使用第三輪半監督玩具 YOLO（信心門檻 0.44）及第二輪半監督 DAN（seed 43、五幀指數加權平均）；單部與批次分析皆套用。詳細設定請見 [桌面介面 README](integrated_analysis_ui/README.md)。舊版核心分析入口 `run_integrated.cmd` 仍使用原模型預設值，可選擇影片或指定單支影片或資料夾（本層依檔名排序，不遞迴）：

```powershell
.\run_integrated.cmd --input 'D:\影片\受試者.mp4'
.\run_integrated.cmd --input 'D:\影片資料夾'
```

相對路徑從本專案解析，輸出預設在本專案 `logs/`。每部影片、每次執行建立唯一檔名，不覆蓋舊結果。所有計時使用來源影片時間；逐幀處理、不跳幀，處理不及時播放會變慢。暫停、輸入 ID 和手動框選不推進影片時間。不播放音訊。

```powershell
# 不顯示視窗、處理完整影片
.\run_integrated.cmd --input 'D:\影片\受試者.mp4' --headless

# 只驗證前 600 幀，同時保存逐幀診斷，方便核對
.\run_integrated.cmd --input 'D:\影片\受試者.mp4' --headless --max-frames 600 --frame-log

# 選配：匯出 1920×1080 標註影片
.\run_integrated.cmd --input 'D:\影片\受試者.mp4' --export-video
```

## 操作

使用按鍵前請將輸入法切換為英數模式；中文組字可能攔截 I／R／C／S 等按鍵。視窗內可用 Ctrl+空白切換輸入法。

右側資訊欄使用粗體與自動換行，過長檔名、ID 清單或提示以省略號摘要；輸入中的長 ID 保留末尾及游標。啟動視窗依可用畫面縮放並預留邊界。座位未固定時顯示自動校正所需的連續穩定秒數，只有 C 後開放手動框選期間才顯示倒數。「最近彙整窗口：5–10 秒」表示窗口起訖時間；若只含部分資料會另外標示。

| 按鍵 | 功能 |
| --- | --- |
| 空白鍵 | 暫停／繼續 |
| I | 暫停讀取並輸入可見人物 ID；Enter 確認，Backspace 修改，Esc 取消輸入 |
| R | 重新自動選人；已固定座位保留 |
| C | 立即取消座位，開放 10 秒來源影片時間供手動框選，同時開始新的穩定框校正 |
| S | 在 C 後 10 秒內手動框選；Enter 確認後立即固定，Esc 取消；框選期間影片時間停止 |
| N | 切換下一部影片，清除上一部所有人物與座位基準 |
| Q／Esc／關閉視窗 | 結束並保留已處理紀錄與片尾不足 5 秒的窗口 |

I 只能選擇當幀真正偵測配對的 OC-SORT ID，不能選灰色預測框；不需先收集肩寬。指定從下一個新影格生效，會增加 `selection_generation`、清除舊人的動作／手部歷史及坐姿基準。重選相同 ID 也視為新代次。CLI 可使用 `--target-id 2`，在第一次實際觀測到該 ID 後指定；之後漏檢仍立即重新自動選人，不會一直等原 ID。

自動選人沿用肩寬：有效樣本約 2 秒、至少 10 份，多人合格時選原影片像素肩寬中位數最小者，候選差距不足則繼續等待。這不是年齡辨識。目標缺少當幀實際偵測配對時立即重選；姿態不足仍持續送入後續影格推論，預設取消每兩秒重建模型（`pose_recovery_seconds=0` 表示停用）。連續姿態不足 10 秒的選人流程仍保留，但不清除已完成的影片測量基準。模型發生推論錯誤、目標漏檢或手動重選時，仍可關閉並重新建立必要的模型實例。

**2026-11-11 固定測量基準：**每部影片為一名固定位置受試者及固定相機。揮手肩寬優先採首次可用的校正肩寬，沒有時採首次有效雙肩距離；一旦取得，之後的肩寬或新校正值不再覆蓋。搖頭固定首次採用的雙耳／雙眼組合與距離，中性位置在首次穩定 0.5 秒後固定；當幀頭部連線中心與方向仍持續更新，投影除以固定距離，避免轉頭使耳距縮短而放大比例。趴桌在原本直坐校正完成後固定頭部高度與肩寬。漏檢、R、手動 ID 與自動重選只清除動作證據／持續計時，保留上述完成的基準；尚未完成的校正仍須重新收集連續有效資料。換影片建立新的偵測器，才重新測量。缺失影格仍為未知，不能沿用舊關鍵點或補算事件。

## 六項 5 秒輸出

固定、不重疊的來源窗口為 `[0,5)`、`[5,10)` 等，邊界影格只屬於後一窗口。每個窗口依 **`target_id`、`selection_generation` 分列**；不同人的證據不相加。窗口從中途選人、切換 ID 或重選時，該人的列可能只涵蓋部分窗口，不換算成完整 5 秒。

| 欄位 | 意義及門檻 |
| --- | --- |
| `toy_interaction` | 四類玩具 `toy/basic/toy3D/basic3D` 全部納入。任一目標手框與玩具框 IoU > 0 觸發一幀；每個來源一秒桶至少 3 幀觸發，該秒算 1 個互動秒；同一 5 秒窗口至少 3 個互動秒才為 1，否則 0。 |
| `emotion` | 0=中性、1=正向、2=無偵測。該 ID／代次列的有效表情影格須嚴格超過全部觀察影格的 50%；否則為 2，包含剛好一半。有效比例過半後，正向影格至少 5 幀為 1，否則 0。 |
| `head_shake` | 先以 0.5 秒穩定資料建立中性參考，投影偏移達 ±0.15、計數間隔至少 0.15 秒，最近 2 秒至少 4 次左右交替抵達。確認成立至少 5 幀為 1，否則 0。 |
| `both_wave` | 左右手在共同最近 2 秒範圍各自符合水平搖晃規則，段落時間不需同步；雙手近期證據成立至少 5 幀為 1，否則 0。逐幀診斷另記單手狀態。 |
| `table_rest` | 當窗口含有已確認頭部連續接近拼圖板參考線滿 1 秒的影格時為 1，否則 0。 |
| `seat_leave` | 有效當幀人物框覆蓋座位框的面積比例 < 0.5 連續至少 1 秒才確認，玩具／骨架不再附加限制。確認後的成立影格至少 5 幀為 1，否則 0。精確確認時間另記事件欄，候選幀不回填。 |

影格數門檻皆不要求連續；單幀有多個玩具、兩手同時碰到玩具也只計一次。玩具手框外擴 5%，沿用約 0.5 秒玩具框緩衝；雙手皆無法取得時該幀記未知，仍可用有效臉部做表情推論。玩具互動代表影像中的框重疊，不代表實體接觸或專注力。

表情只對可信目標裁切內的 Holistic 人臉進行 DAN 推論，RGB、224×224、ImageNet normalization，正向分數嚴格 > 0.5。無可信目標、無臉、臉過小或無效時為 2。沿用結果顯示時不重複累計為新推論；每個來源影格只計一次。不同 FPS 的相同影格門檻代表的秒數不同，因此保留來源 FPS 與影格計數。

搖頭／水平搖晃／趴桌先通過逐幀條件，再做 5 秒彙整。水平搖晃以固定肩寬正規化的腕部水平單向段判斷：最大跨度之外另有至少兩段達 `max(最大跨度×0.8,肩寬×0.05)`，最大段及兩段合格段各自耗時皆嚴格小於 0.25 秒，水平總跨度至少是垂直總跨度的 1.5 倍。各行為可同時為 1。

## 固定座位

初次鎖定目標後，只收集當幀真正偵測配對的目標人物框；**不要求臉部或雙肩骨架**。同一身分須連續觀察至少 10 秒、至少 10 個有效框，且人物框中心相對本輪起點的歐氏距離不得超過起始框寬的 25%。剛好 25% 仍符合；超過就以目前框重新開始 10 秒。只比較中心位移，框大小變化本身不重計。

完成時對所有有效框的 `left/top/right/bottom` 分別取算術平均，固定作座位基準。不是每幀跟隨人物移動，也不是框椅子本體。未完成校正遇漏檢、身分／代次改變或來源時間中斷會重新收集；已完成座位通常跨 ID、重新選人、R 及姿態重建保留，另可依 IoU 長時間偏移自動替換，或於框與骨架同失效超過 1.5 秒時自動取消。

**同時失效自動取消：**只有人物框與有效骨架都不可用才累計。人物框需為當幀真實、有效且在影像內的偵測配對，預測框不算；骨架需為當前有效目標姿態，不能使用快取。恰好 1.5 秒仍保留座位，超過才取消。持續有新來源影格但兩者皆缺失時，計時可跨自動重選的 ID／代次；觀測來源間隔大於 0.25 秒則重新計時，不能把未觀察的時段當作持續失效。此規則適用自動或手動固定的座位。取消清除舊基準、離座及更新歷史；恢復後沿用初次穩定 10 秒／至少 10 框／25% 中心位移限制重新建立座位。

**座位自動更新：**有效目標人物框與目前座位框 IoU **連續在 50%～70%（含兩端）滿 5 秒**，並已有完整最近 **10 秒**連續有效觀測、至少 10 框時，當幀以 `(更新時刻−10秒,更新時刻]` 框四角算術平均替換座位框。平均歷史可包含進入 IoU 區間之前的有效框。資料不足則保留舊框繼續等待，不套初次 25% 位移限制。曾確認離座時，須先完成可信歸席條件才重新開始更新觀察。

IoU 離開區間會清除五秒觀察，獨立的有效框平均歷史保留；人物漏檢／預測框、無效框、來源中斷、換 ID／代次、R、C 或新座位則清除歷史。更新後對新框重算當幀 IoU，重新開始新一輪歷史與觀察。手動固定座位也適用此規則。畫面和主 CSV 均保留更新計時、次數、來源時間、框數及新框座標。

按 C 後立即停用舊座位，手動窗口為 `[取消時間, 取消時間+10秒)`。按 S 所選的有效框立即固定，不需骨架或再等 10 秒；越界、黑邊、資訊欄、空框或取消不生效。若沒有手動框，仍須滿足新一輪連續穩定 10 秒才能自動建立；持續移動／漏人就繼續等待，不能在資料不足時強制平均。

座位建立後，離座只依真實有效人物框的座位覆蓋率 <0.5 連續滿 1 秒判斷。玩具接觸與骨架仍可保留診斷值，但不影響離座計時。來源秒數可跨五秒窗口；確認時刻記事件，前一秒候選不回填。

座位覆蓋率回到 0.5（含）以上、人物漏檢、無效人物框、來源間隔大於 0.25 秒、換 ID／代次、R、C 或新座位都重設離座連續時間。預測框不能提供低覆蓋率證據。

使用 `seat_departure_seconds`／`--seat-departure-seconds` 調整離座秒數，預設 1 秒。舊 `seat_no_toy_seconds` JSON 和 CLI 仍作相容別名，名稱不再代表玩具條件。

座位覆蓋率 ≥0.5 即標記在座，即使人物框中心在座位外或骨架不足，也不再標記離座。曾確認離座後，自動更新座位仍須完成覆蓋率 ≥0.5、人物框中心在基準內及可信頭肩的歸席驗證；未通過時在座狀態不受影響，但禁止座位更新。若再次低於 0.5，重新累積一秒。改選另一人保留固定座位，但不接續前人的計時。

## 檔案與缺資料

- `…_windows.csv`：六項主欄、窗口、ID／代次、實際觀察區間、逐項有效／未知／成立影格、互動秒數與每秒診斷。
- `…_metadata.json`：設定、模型 SHA256、版本、選人／座位操作、結束原因與總計。
- `…_frames.csv`：僅 `--frame-log` 時輸出，含每個新來源影格的證據，可獨立核對窗口。
- `…_annotated.mp4`：僅 `--export-video` 時輸出，不含音訊。

CSV 為 UTF-8 BOM，可供 Excel 開啟。玩具與身體主欄的 0 表示「未達成立門檻」，並不保證有充分資料證明未發生；請配合 `*_valid_frames`／`*_unknown_frames`。表情缺資料則直接使用 2。`unknown/calibrating/candidate` 為身體的未知證據，未確認的候選不計入成立幀。

逐幀診斷新增 `seat_coverage`（交集面積／座位面積，範圍0～1，未知留空）；`seat_iou` 仍保留真正 IoU 作座位更新診斷。另記低覆蓋率連續秒數、歸席限制、左右手搖晃狀態與更新資料。主窗口 CSV 保留更新計時、歷史長度、樣本數、累計次數、最近更新時間／框及 `seat_reselection_events_json`、`seat_departure_events_json`。離座事件同時保留 `coverage` 與真正 `iou`，metadata schema_version 為 4；主窗口仍為 56 欄，逐幀為 43 欄。另記 `seat_dual_loss_seconds`、`seat_dual_loss_active`、`seat_invalidation_count`、`seat_invalidation_events_json`；即使取消當幀已無選定人物，仍保留自動取消事件。未開 `--frame-log`，metadata 也保留 `seat_reselections`、`seat_departures` 及 `seat_invalidations`。舊 `seat_no_toy_seconds` 只作歷史診斷，正式離座秒數看 `seat_departure_condition_seconds`。`verify_windows.py` 可重算窗口及有逐幀來源的新診斷，不重跑模型或底層狀態機。

`observed_start/end_seconds` 是實際觀察點範圍，不代表該狀態持續了整段時間。`observation_segments_json` 保留同一身分不連續的觀察片段。`Partial_Window`、`selection_partial`、`source_gap` 標示片尾、中途選人或未觀察時段；不補造缺失窗口。片尾不足 3 個互動秒時，玩具不會因縮短窗口降低門檻。

## 設定與驗證

**2026-11-11 趴桌獨立局部骨架：**預設 `partial_table_rest=true`，可用 `--no-partial-table-rest` 回到原本完整骨架及固定頭部子集的限制。初次直坐校正仍須原本可靠雙肩及鼻尖（或至少三個固定臉部點），連續2秒、至少10樣本；同時為鼻尖、眼部、雙耳及嘴角（Pose索引0～10）各自記錄相對共同頭部參考的二維偏移。每個點須在該輪累積至少10個可靠觀測才建立參考；校正完成後偏移、頭高及肩寬全數固定，不在趴桌或遮擋時新增／重學基準。

已建立基準且當幀有可信的真實人物框時，雙肩或肘腕品質不足仍可用單一可靠頭部點。頭部點需要 visibility／presence ≥ 0.7、有效座標與已校正偏移。頭部離開容許高度、頭部漏檢、身分不明或來源中斷時會重新計時。最近的拼圖板框跨人物重選保留，換影片時清除。尚未偵測到 `basic` 時，趴桌為未知。

畫面標示採用的局部頭部點與拼圖板參考框，沿用歷史框時會標示上次偵測。逐幀 CSV 的 `table_rest_detail`、`table_rest_head_index`、`table_rest_partial_pose` 記錄證據。metadata 的 `table_rest_reference` 保存固定頭部偏移與樣本數，`table_rest_board_reference` 保存最後一次偵測到的拼圖板框及來源時間。`verify_windows.py` 可用逐幀紀錄核對窗口規則。

此規則以516項測試、真實450幀輸出，以及70幀合成遮擋控制器驗證。合成案例2.0秒開始局部候選、3.0秒確認；4.5秒頭部消失後未知，4.6秒重新開始，5.6秒再確認。真實片段未觸發局部骨架分支，不能作為真實趴桌改善幅度的證據。驗證位於 `logs/verification/partial_posture_20261111/`。

**2026-11-11 1080p 分析輸入：**預設 `input_resolution="1080p"`；每幀仍從原檔正常解碼，在預讀工作中以 `INTER_AREA` 等比例縮到1920×1080範圍內，再交給所有模型。不裁切、不補黑邊、不放大低解析度影片，不變更來源FPS、時間戳或影格數，也不改寫原片。非16:9及直式影片依範圍縮小（例如1080×1920→608×1080），寬高僅有整數像素取整誤差。這不是直接以1080p解碼4K壓縮碼流，原尺寸解碼成本仍存在。

若要回到原解析度，可設 `input_resolution="original"` 或使用 `--input-resolution original`。同一影片不在途中改變處理尺寸；解碼尺寸若改變，程式會停止該片，避免把不同尺度混入固定肩寬、耳距或座位基準。手動框選、骨架、手臉、玩具、座位及CSV像素座標全採同一處理尺寸；原版API中帶有 source／original 字樣的幾何函式，是指其收到的未裁切分析影格，不能直接當成原檔像素。

metadata schema_version=5，新增 `input_geometry`，使用實際解碼影格記錄 `source_size`、`processing_size`、`source_to_processing_scale=[scale_x,scale_y]`、插值方式與座標系統。將CSV座標映回原檔解碼影格時，使用 `source_x=processing_x/scale_x`、`source_y=processing_y/scale_y`。一般4K→1080p兩軸比例皆為0.5；奇數尺寸可能略有不同，應使用記錄值。五秒主CSV及逐幀欄位數仍為56／43，`source_frame_index`與時間仍是原始來源值。

同一段4K／30FPS影片各450幀，現有共享骨架、並行與預讀皆開啟，排除前30幀暖機、包含離屏繪圖及逐幀CSV：原解析度17.61→1080p 19.86 FPS（+12.80%）；鎖定目標15.41→17.63 FPS（+14.40%）。450幀的順序、時間戳與選定ID／代次一致，4列窗口六項主判定相同，兩版獨立重算皆通過。逐幀框、分數與部分動作有效／校正幀數仍有差異；例如玩具觸發277→285，表情有效幀均為296。本次片段未驗證所有動作的人工標註準確率。報告：`logs/verification/input1080_20261111/comparison.json`。

**2026-11-11 單一骨架流程：**主程式預設 `landmark_backend="shared_pose"`。保留現有 Tasks Pose 選人、身分驗證及骨架推論；把原 Holistic 圖中的 `PoseLandmarkCpu` 節點移除，讓原本的手部重裁切／追蹤與精細臉部模型直接接收同幀已驗證的33個原始骨架點（含深度與品質）及相同人物裁切。沒有新增手臉模型、下載權重或變更精度。鎖定目標後不再由 Holistic 重複推論人體；初始選人仍按原規則評估候選者。

座標必須對應同一個裁切框，缺少原始骨架、身分不確定或裁切不符時輸出未知，不重用舊骨架。手臉追蹤仍在 ID／代次改變時清除，表情保留目標範圍與鼻尖對齊檢查，手部缺失不連帶清除有效臉部。`AttentionFrame.holistic` 為相容舊程式的資料欄名，共享模式內容由新手臉圖產生，並非另外運行完整 Holistic。此圖重用已安裝的 `mediapipe==0.10.21` 內建資產，故仍應依 requirements 的固定版本安裝。

需要回到舊的雙骨架流程時，可設 `landmark_backend="holistic"` 或使用 `--landmark-backend holistic`。metadata 的 `execution.landmark_backend` 與啟動訊息會標示實際選項。並行與預讀設定照常生效；所有行為門檻、固定影片測量基準及CSV欄位不變。

同一支4K影片每模式450幀（排除30幀暖機、含離屏預覽及逐幀CSV），並行舊流程14.94→共享流程17.82 FPS；鎖定目標12.59→15.61 FPS。追蹤與身體動作逐幀0差異，六個五秒主判定欄一致，兩模式獨立窗口重算通過。由於手臉ROI改由同一份Tasks骨架引導，逐幀手框、臉框與表情機率並非完全相同：本段玩具有效幀290→288、觸發286→277，表情有效295→296；未作人工動作標註準確率驗證。詳見 `logs/verification/shared_pose_20261111/comparison.json`。不能將本段的窗口一致解讀為所有影片結果均不變。

**2026-11-11 並行處理：**主程式預設開啟 `parallel_inference=true` 與 `prefetch_frames=true`。每幀先完成 GPU 人物偵測，再讓單一玩具工作執行緒與同幀的 CPU 骨架／Holistic 同時執行；結果到齊才合併、辨識表情及寫入 CSV。每個模型仍依來源順序處理，沒有跳幀或沿用上一幀預測。影片另以一個工作執行緒預讀下一幀，並在讀取當下保存該幀時間，避免預讀推進解碼器後取錯時間戳。最多保留一個預讀影格；暫停或手動框選期間不消耗它、不推進分析時間。結束、換片或例外時先等待工作結束，再釋放模型與影片。

如需回到循序處理，將以上兩個 JSON 值設為 `false`，或使用 `--no-parallel-inference --no-prefetch-frames`；可個別停用。metadata 的 `execution` 保留有效模式，CSV 欄位與所有動作門檻不變。修改設定後需重新啟動程式。

同一支 4K／30 FPS 影片的 450 幀實測（排除前30幀暖機，含離屏完整預覽與逐幀CSV，不含實際視窗顯示及waitKey）：平均 FPS 11.69→14.27；鎖定目標完整分析 9.83→11.99，約提升22%。兩模式450列逐幀CSV與4列五秒窗口CSV完全一致，並各自通過獨立重算。詳見 `logs/verification/parallel_20261111/comparison.json`。此為單一片段結果，非所有影片的速度或準確率保證；目前介面顯示的FPS未完整包含GUI耗時，故與本段吞吐量定義不同。

預設讀取 `settings.json`，命令列優先。可使用 `--settings` 指定另一個平面 JSON；修改後需重新啟動。完整選項：

```powershell
.\.venv\Scripts\python.exe -B integrated_app.py --help
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B verify_windows.py 'logs\…_frames.csv' 'logs\…_windows.csv'
```

`verify_windows.py` 只讀既有 CSV，以獨立程式重新計算六項輸出，不執行模型、不改寫紀錄。驗證結果見 `VERIFICATION.md`。

## 人物偵測 GPU

預設 `detector_backend=auto`、`detector_device=auto`，優先以 ONNX Runtime CUDA 執行原本的 YOLOX-Nano。模型、416×416 BGR float32 輸入、信心門檻、解碼、NMS 與逐幀規則皆沿用原設定；不跳幀、不以追蹤預測框取代當幀偵測。GPU 關閉 TF32，仍可能因浮點運算差異在門檻附近產生不同的人物框。

啟動時會顯示實際後端與裝置。`auto` 若無法初始化 GPU，會顯示原因並改用 OpenCV CPU；每次輸出的 metadata 亦記錄實際後端、providers、版本與 fallback 原因。明確指定 `cuda` 時啟動失敗會報錯，影片途中推論失敗也會報錯。

```powershell
# 強制人物偵測使用 GPU，適合確認 GPU 安裝成功
.\run_integrated.cmd --detector-backend onnxruntime --detector-device cuda

# 使用原本的 OpenCV CPU 人物偵測
.\run_integrated.cmd --detector-backend opencv --detector-device cpu
```

`--device` 仍控制玩具與表情的 PyTorch 裝置；人物偵測使用獨立的兩項選項。

## 環境安裝

本機驗證使用 Python 3.11.13、torch 2.9.1+cu128／torchvision 0.24.1+cu128。新的電腦可使用 Python 3.11 建立乾淨環境；下列安裝 CPU 版 PyTorch，不需要複製原本的 conda 或虛擬環境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe fetch_models.py
.\.venv\Scripts\python.exe fetch_models.py --verify-only
```

本機 NVIDIA GPU 安裝使用 CUDA 12.8 版 PyTorch，以及 CUDA 12／cuDNN 9 版 ONNX Runtime。若改用 GPU，在上述環境執行：

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"
```

同一環境請選用 `onnxruntime-gpu`，不要另外並裝 `onnxruntime` CPU 套件。GPU 相依固定為 `onnxruntime-gpu==1.26.0`，搭配上述 CUDA 12.8 環境；更新版本前請核對 [ONNX Runtime CUDA 相依表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)。僅安裝 `requirements.txt` 的 CPU 環境仍可啟動。

模型放在本專案 `models/`；下載與 SHA256 見 `models/README.md`，程式來源紀錄見 `SOURCE_PROVENANCE.json`。公開 Git 儲存庫僅包含程式、設定、測試與文件；來源影片、人物影格、逐幀預測、CSV、執行紀錄及本機環境不隨專案提供。請自行準備輸入影片。

官方 OC-SORT 與 DAN 授權隨程式保留，第三方來源見 `THIRD_PARTY_NOTICES.md`。此整合版只推論、不重訓、不讀取或複製共享資料集。後續若增加訓練，資料仍須直接使用 `Path(__file__).resolve().parent.parent / "emotion_dataset"` 的原切分及 `0=neutral、1=positive` 標籤；2 僅為影片推論缺資料代碼，不新增訓練類別。

現有測試驗證程式規則與可執行性；尚未以人工標註量測整合後的影片辨識準確率。追蹤 ID 可能交換，肩寬選人可能選錯，表情不等同內在情緒，身體動作也不直接代表不耐煩。

Maintainer: `guanboLu`
