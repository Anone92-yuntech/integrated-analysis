# 目前偵測規則與設定

依 2026-11-10 使用者最新要求更新。所有秒數都是來源影片時間。設定預設讀取 `settings.json`，命令列優先，修改後重新啟動。

## 本次變更

| 項目 | 目前規則 |
|---|---|
| 搖頭 | 中性參考至少 0.5 秒。鼻尖相對固定耳／眼連線投影偏離中性達 ±0.15，兩次計數至少間隔 0.15 秒。最近 2 秒至少 4 次左右交替抵達，同側停留不重計。 |
| 單手水平搖晃 | 手腕扣除當幀肩中心，以固定肩寬正規化。在最近 2 秒依左右轉折取得單向橫移段，最低跨度為肩寬 5%。找出最大跨度後，另有至少兩段達 `max(最大跨度×0.8, 0.05)`。最大段與兩段合格段各自耗時均須嚴格小於 0.25 秒。水平總跨度至少為垂直總跨度 1.5 倍。 |
| 雙手水平搖晃 | 左右手在同一最近 2 秒範圍各自達標即可，段落時間不必同步。主 CSV 保留 `both_wave` 名稱，逐幀 CSV 另有 `left_wave`、`right_wave`。 |
| 趴桌 | 使用當幀 `basic` 框的上緣，漏檢時沿用最近一次偵測的框。完成直坐校正後，可靠頭部點與參考線的垂直距離不超過肩寬的 35%，連續滿 1 秒確認。 |
| 離座 | 只有當幀有效人物框的座位覆蓋率（交集／座位面積）連續低於 0.5 滿 1 秒才確認；覆蓋率≥0.5為在座。玩具與骨架缺失不再作為附加條件。未滿 1 秒為候選，不回填事件。 |
| 座位更新 | IoU 連續在含端點的 [0.5,0.7] 滿 5 秒，且已有完整最近 10 秒有效人物框歷史、至少 10 框，才更新。新框取 `(t−10秒,t]` 四角算術平均。歷史可包含進入 IoU 區間前的有效框，資料不足時繼續等待。 |
| 已離座後的更新限制 | 曾確認離座後，在座只需覆蓋率≥0.5；重新開放座位更新則須先符合覆蓋率≥0.5、人物框中心回到座位內、可信頭肩的歸席條件，才重新觀察更新。只靠更換座位框不能消除未歸席狀態。 |
| 框與骨架同時失效 | 真實有效當幀目標框與有效目標骨架同時不可用，連續嚴格超過 1.5 秒，自動取消目前座位；恰好 1.5 秒不取消。任一訊號恢復就重計。 |
| 自動取消後重新選座 | 清除舊座位、離座與更新／校正樣本，恢復有效人物框後重新進行穩定 10 秒、至少 10 框、中心位移≤起始框寬25%的初次校正。無需等待 C 的手動窗口，不新增逐幀骨架校正門檻。 |

單向段使用最低 5% 肩寬的反向移動作為轉折確認，抑制小幅抖動。當前未結束的最後一段，只要已觀察到足夠跨度也可納入；不預測未來端點，不跨缺失資料插值。最大跨度從所有有效單向段決定，再檢查其速度，不能先排除慢速最大段後改挑較小快速段。

原本的 2 Hz、3 次完整往返、1.5 秒持續時間、25% 擺幅上限及 12 樣本限制均停止參與水平搖晃判斷。舊 MotionConfig 欄位僅保留建構相容性，不代表仍有判斷作用。

## 可調設定

| JSON 鍵 | 預設值 | 說明 |
|---|---:|---|
| `pose_recovery_seconds` | 0.0 | 停用定時重建姿態模型；正值為額外重建間隔，0 不再代表立即重建 |
| `motion_window_seconds` | 2.0 | 搖頭／手部最近觀察範圍 |
| `head_calibration_seconds` | 0.5 | 中性參考觀察時間 |
| `shake_threshold` | 0.15 | 相對耳／眼距的轉向比例 |
| `shake_min_interval` | 0.15 | 相鄰極值計數間隔 |
| `shake_min_turns` | 4 | 交替到達次數，首側算一次 |
| `wave_min_amplitude` | 0.05 | 固定肩寬的最低單向跨度 |
| `wave_relative_span_ratio` | 0.8 | 另兩段相對最大跨度的下限 |
| `wave_required_other_segments` | 2 | 最大段之外須合格的段數 |
| `wave_max_segment_seconds` | 0.25 | 每段耗時須嚴格小於此值 |
| `wave_horizontal_vertical_ratio` | 1.5 | 水平跨度／垂直跨度下限 |
| `posture_use_toy_board` | true | 以當前或最近一次的 `basic` 框上緣作為拼圖板高度 |
| `posture_toy_board_tolerance` | 0.35 | 頭部與拼圖板框上緣的最大垂直距離，單位為固定肩寬 |
| `posture_hold_seconds` | 1.0 | 頭部持續接近參考高度的確認秒數 |
| `seat_coverage_threshold` | 0.5 | 交集／座位面積，在座含端點；低於門檻才計時離座 |
| `seat_departure_seconds` | 1.0 | 連續低覆蓋率確認時間 |
| `seat_reselect_seconds` | 5.0 | IoU 區間連續觀察時間 |
| `seat_reselect_average_seconds` | 10.0 | 新座位平均歷史長度 |
| `seat_tracking_loss_seconds` | 1.5 | 框與骨架同失效須嚴格超過此秒數才取消座位 |
| `seat_reselect_iou_min/max` | 0.5 / 0.7 | 含兩端的更新區間 |

CLI 將底線換為連字號，例如 `--shake-threshold 0.15`、`--seat-departure-seconds 1`。舊 JSON `seat_no_toy_seconds` 與旗標 `--seat-no-toy-seconds` 仍接受為離座秒數的相容別名，已不表示玩具條件。

## 資料與計時重設

- `partial_table_rest=true`：建立固定直坐基準後，當幀目標可信且無他人歧義時，可獨立使用一個已校正可靠頭部點。頭部離開容許高度、可靠頭部點缺失、身分不明或來源間隔大於 0.25 秒時重計。只由 `basic` 框更新拼圖板，同幀多個 `basic` 時選面積最大者，漏檢與重選人時沿用最近座標。首次偵測前判為未知。
- metadata v6保存 `table_rest_reference`；逐幀CSV新增趴桌原因、頭部點索引及局部骨架旗標，欄名分別為 `table_rest_detail`／`table_rest_head_index`／`table_rest_partial_pose`，逐幀46欄、主窗口56欄。`--no-partial-table-rest` 可回退此分支。

- 預設 `input_resolution=1080p`：原始解碼後才等比例縮入1920×1080，低解析度不放大，所有模型／手動ROI／測量基準／CSV像素座標統一採處理解析度。來源影格及時間不改；metadata v5 的 input_geometry 記錄實際原／處理尺寸及兩軸比例，需映回原檔時分別除以比例。`original` 可關閉縮圖。每片解析度固定，來源尺寸變動會停止，不能把尺度變化帶入已固定的基準。

- 預設 `landmark_backend=shared_pose`：原 Holistic 手臉子圖接收同幀、同人物裁切、通過既有Tasks身分驗證的原始33點，不再自行推論另一份身體骨架。缺少原始點、裁切不同或身分不可信時未知；不以快取資料補幀。手臉權重、精度與細化設定保留，但ROI來源改變可能造成手框、臉框、玩具與表情逐幀結果不同；各動作門檻與五秒彙整條件不變。`landmark_backend=holistic` 可回退雙骨架作比較，並行與預讀仍可用。

- 並行僅適用互相獨立的同幀工作：人物偵測完成後，玩具推論可與CPU骨架／手臉分析重疊；同幀結果到齊才合併，下一幀仍按來源順序處理。預讀僅緩存下一個影格及讀取當下時間戳，暫停不消耗預讀影格。`parallel_inference`／`prefetch_frames` 預設 true，均可獨立設 false；不改動幀數、窗口門檻、ID／代次、缺失計時、精度或既有模型。

- 同一影片只含一名固定位置受試者：已完成的揮手肩寬、搖頭耳／眼距與中立值、趴桌頭高／肩寬跨漏檢及 ID／代次／R 保留。換影片才清除；動作歷史與候選持續時間仍按缺失規則重計。搖頭用當幀鼻尖相對當幀頭部中心、沿當幀耳／眼連線方向的像素投影除以固定初始耳／眼距，不能每幀重算比例分母。原 0.5 秒中立及趴桌直坐校正時間不變。
- 預設不每兩秒重建姿態模型，後續影格持續推論。原本連續姿態不足 10 秒的重新選人仍保留，完成的影片基準不受影響；推論錯誤的模型資源恢復仍保留。

- 人物漏檢、預測框、無效框、換 ID／代次或座位基準更換，不接續前人的離座／座位更新觀察。同時失效取消計時跨自動重選 ID／代次及保留座位的軟重設持續累計，避免漏檢重選把失效時鐘洗掉。
- 離座的座位覆蓋率回到 0.5（含）以上重計。來源間隔大於 0.25 秒中斷座位持續觀察與平均歷史。
- 搖頭／手部來源間隔大於 0.2 秒或所需關節缺失，清除相關歷史。關節品質仍須通過 `landmark_confidence` 與幾何檢查。
- 初次座位仍採穩定 10 秒、至少 10 框、中心位移不超過起始框寬 25% 的四角平均。C／S 手動操作維持原規則。
- 同時失效僅使用新來源影格的當前證據；大於 0.25 秒來源觀測缺口會重設失效時鐘。手動 C、建立新座位或完整重設亦清除該時鐘。自動取消不開啟手動選框倒數，同一舊座位只發生一次取消事件。

## CSV 與畫面

五秒窗口固定為 `[0,5)`、`[5,10)`，依 ID／代次分列。趴桌滿 1 秒後，確認影格所在窗口立即為 1，候選時間不回填。搖頭、雙手水平搖晃與離座仍須該窗口有至少 5 個確認影格才為 1。

離座確認時刻另記 `seat_departure_events_json`，因此即使窗口未累積 5 個 active 幀，也會保留確認事件。候選的前 1 秒不回填。逐幀 `seat_departure_event` 與 metadata 的 `seat_departures` 保留相同確認資訊。

| 主 CSV 新欄位 | 意義 |
|---|---|
| `seat_reselect_band_seconds` | 該列最後觀察幀的連續區間秒數 |
| `seat_reselect_history_seconds` | 可用有效框歷史長度，最多顯示平均窗口長度 |
| `seat_reselect_sample_count` | 目前平均候選框數 |
| `seat_reselection_count` | 該影片累計自動更新次數 |
| `seat_last_reselection_time_seconds` | 最近一次更新的來源秒數 |
| `seat_last_reselection_sample_count` | 最近一次更新實際使用的框數 |
| `seat_last_reselection_roi` | 最近更新的新座位框 `[x1,y1,x2,y2]` |
| `seat_reselection_events_json` | 本窗口、該 ID／代次內的完整更新事件 |
| `seat_departure_events_json` | 本窗口、該 ID／代次內的離座確認事件 |
| `seat_dual_loss_seconds` | 本列最後觀察幀的框／骨架同失效連續秒數 |
| `seat_dual_loss_active` | 當幀是否同時失效，1／0；不等於已取消座位 |
| `seat_invalidation_count` | 本影片因同時失效而自動取消座位的累計次數 |
| `seat_invalidation_events_json` | 本窗口的自動取消事件，含來源時間、失效起點／時長、舊座位框、版本與原因；未選人列仍保留 |

畫面顯示區間更新計時、有效歷史秒數與框數、累計次數、最近更新時間與新框。`seat_no_toy_seconds` 僅保留舊診斷相容性，離座連續計時應使用 `seat_departure_condition_seconds`。

逐幀新增 `seat_dual_loss_seconds`、`seat_dual_loss_active`、`seat_invalidation_count`、`seat_invalidation_event`。當幀取消事件僅記一次，metadata 的 `seat_invalidations` 即使不開逐幀 CSV 也保留。主 CSV 現為 56 欄，逐幀 CSV 為 42 欄。

## 覆蓋率與 IoU 的分工（2026-11-11）

在座與離座使用 `intersection(person box,seat ROI)/area(seat ROI)`。框內覆蓋視為矩形幾何覆蓋，並非身體像素分割。座位更新仍使用真正 IoU 的原設定。逐幀 `seat_coverage` 為0～1或未知空白，`seat_iou` 保留真正 IoU；離座事件新增 coverage，metadata schema_version=4。五秒主欄及確認滿一秒後至少五個 active 幀規則不變。舊 seat_iou_threshold／--seat-iou-threshold／SeatConfig(iou_threshold=...) 仍接受，作為 coverage_threshold 的相容別名。
