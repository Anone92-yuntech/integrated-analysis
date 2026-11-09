# 目前偵測規則與設定

依 2026-11-09 使用者最新要求更新。所有秒數都是來源影片時間。設定預設讀取 `settings.json`，命令列優先，修改後重新啟動。

## 本次變更

| 項目 | 目前規則 |
|---|---|
| 搖頭 | 中性參考至少 0.5 秒。鼻尖相對固定耳／眼連線投影偏離中性達 ±0.15，兩次計數至少間隔 0.15 秒。最近 2 秒至少 4 次左右交替抵達，同側停留不重計。 |
| 單手水平搖晃 | 手腕扣除當幀肩中心，以固定肩寬正規化。在最近 2 秒依左右轉折取得單向橫移段，最低跨度為肩寬 5%。找出最大跨度後，另有至少兩段達 `max(最大跨度×0.8, 0.05)`。最大段與兩段合格段各自耗時均須嚴格小於 0.25 秒。水平總跨度至少為垂直總跨度 1.5 倍。 |
| 雙手水平搖晃 | 左右手在同一最近 2 秒範圍各自達標即可，段落時間不必同步。主 CSV 保留 `both_wave` 名稱，逐幀 CSV 另有 `left_wave`、`right_wave`。 |
| 離座 | 只有當幀有效人物框與座位框 IoU 連續低於 0.5 滿 2 秒才確認。玩具與骨架缺失不再作為附加條件。未滿 2 秒為候選，不回填事件。 |
| 座位更新 | IoU 連續在含端點的 [0.5,0.7] 滿 5 秒，且已有完整最近 10 秒有效人物框歷史、至少 10 框，才更新。新框取 `(t−10秒,t]` 四角算術平均。歷史可包含進入 IoU 區間前的有效框，資料不足時繼續等待。 |
| 已離座後的更新限制 | 曾確認離座後，須先符合 IoU≥0.5、人物框中心回到座位內、可信頭肩的歸席條件，才重新觀察更新。只靠更換座位框不能消除未歸席狀態。 |

單向段使用最低 5% 肩寬的反向移動作為轉折確認，抑制小幅抖動。當前未結束的最後一段，只要已觀察到足夠跨度也可納入；不預測未來端點，不跨缺失資料插值。最大跨度從所有有效單向段決定，再檢查其速度，不能先排除慢速最大段後改挑較小快速段。

原本的 2 Hz、3 次完整往返、1.5 秒持續時間、25% 擺幅上限及 12 樣本限制均停止參與水平搖晃判斷。舊 MotionConfig 欄位僅保留建構相容性，不代表仍有判斷作用。

## 可調設定

| JSON 鍵 | 預設值 | 說明 |
|---|---:|---|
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
| `seat_departure_seconds` | 2.0 | 連續低 IoU 確認時間 |
| `seat_reselect_seconds` | 5.0 | IoU 區間連續觀察時間 |
| `seat_reselect_average_seconds` | 10.0 | 新座位平均歷史長度 |
| `seat_reselect_iou_min/max` | 0.5 / 0.7 | 含兩端的更新區間 |

CLI 將底線換為連字號，例如 `--shake-threshold 0.15`、`--seat-departure-seconds 2`。舊 JSON `seat_no_toy_seconds` 與旗標 `--seat-no-toy-seconds` 仍接受為離座秒數的相容別名，已不表示玩具條件。

## 資料與計時重設

- 人物漏檢、預測框、無效框、換 ID／代次或座位基準更換，不接續前人的離座／座位觀察。
- 離座 IoU 回到 0.5（含）以上重計。來源間隔大於 0.25 秒中斷座位持續觀察與平均歷史。
- 搖頭／手部來源間隔大於 0.2 秒或所需關節缺失，清除相關歷史。關節品質仍須通過 `landmark_confidence` 與幾何檢查。
- 初次座位仍採穩定 10 秒、至少 10 框、中心位移不超過起始框寬 25% 的四角平均。C／S 手動操作維持原規則。

## CSV 與畫面

五秒窗口仍固定為 `[0,5)`、`[5,10)`，依 ID／代次分列。玩具互動、表情與趴桌規則維持原設定。搖頭、雙手水平搖晃、趴桌、離座的主欄仍須窗口內至少 5 個確認 active 幀才為 1。

離座確認時刻另記 `seat_departure_events_json`，因此即使窗口未累積 5 個 active 幀，也會保留確認事件。候選的前 2 秒不回填。逐幀 `seat_departure_event` 與 metadata 的 `seat_departures` 保留相同確認資訊。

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

畫面顯示區間更新計時、有效歷史秒數與框數、累計次數、最近更新時間與新框。`seat_no_toy_seconds` 僅保留舊診斷相容性，離座連續計時應使用 `seat_departure_condition_seconds`。
