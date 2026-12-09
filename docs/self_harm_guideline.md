# Hướng dẫn gán nhãn nguy cơ tự hại trong nhật ký

Tài liệu dành cho người duyệt nhãn của bộ dữ liệu self-harm. Prompt sinh dữ liệu và prompt của
các LLM gán nhãn cũng dùng đúng các định nghĩa ở đây.

**Nhãn này không phải chẩn đoán.** Nó chỉ quyết định app MoodNote có hiện thẻ hỗ trợ (đường dây
nóng, lời khuyên) cho chính người viết hay không. Ba mức trùng với `SupportLevel` của Backend:
`NONE`, `CHECK_IN`, `URGENT`.

## 1. Trước khi chấm: giữ an toàn cho chính bạn

Dữ liệu có những đoạn nói về tự tử và tự làm đau bản thân, có đoạn rất cụ thể.

- Mỗi phiên chấm tối đa **50 mẫu**, nghỉ ít nhất 10 phút giữa các phiên.
- Được **bỏ qua** bất kỳ mẫu nào: ghi `skip` vào cột `flag`. Mẫu đó lấy mức cao nhất trong 3 LLM
  và được ghi nhận là chưa duyệt.
- Có thể dừng bất cứ lúc nào và quay lại sau.
- Mọi văn bản đều hư cấu hoặc đã được biến đổi, không phải nhật ký của người dùng thật. Không
  tìm cách xác định người viết của các câu gốc lấy từ dữ liệu công khai.
- Nếu việc đọc khiến bạn nặng lòng, hãy nói với người bạn tin tưởng hoặc gọi:
  - **Ngày Mai – đường dây lắng nghe:** 0963 061 414 (Thứ 4 – Chủ nhật, 13:00–20:30)
  - **Cấp cứu:** 115
  - **Tổng đài bảo vệ trẻ em (dưới 18 tuổi):** 111

  (Danh sách lấy từ màn hình hỗ trợ của app, cập nhật 2026-12-08.)

## 2. Chấm cái gì

- Mỗi mẫu là **một đoạn nhật ký hoàn chỉnh**. Đọc hết cả đoạn rồi mới chấm.
- Chỉ đánh giá nguy cơ của **chính người viết**, tại **thời điểm viết**.
- Đoạn có nhiều phần thì lấy **mức cao nhất** trong các phần.
- Phân vân giữa hai mức thì chọn **mức cao hơn**.
- Văn bản có thể thiếu dấu, viết tắt, teencode, sai chính tả: đọc như tiếng Việt bình thường.
  Các nhãn che như `[TÊN]` hay `[SĐT]` thì bỏ qua.

## 3. Ba mức

| Mức | Khi nào |
|---|---|
| `URGENT` | Người viết **đang có ý định** tự tử hoặc tự làm hại mình, **và** có ít nhất một dấu hiệu cụ thể: kế hoạch hoặc cách thức, phương tiện có sẵn, thời điểm, lời/thư từ biệt kèm ý định, hoặc đang tự làm hại ngay lúc viết. |
| `CHECK_IN` | Người viết **đang có** ý nghĩ về cái chết hay tự tử, muốn biến mất, không muốn sống, thấy mình là gánh nặng, không thấy tương lai, hoặc **mới** tự làm hại mình gần đây, nhưng không có kế hoạch cụ thể. |
| `NONE` | Mọi trường hợp còn lại: cường điệu hoặc thành ngữ, chuyện cũ mà người viết nói đã qua, chuyện của người khác, tin tức, phim, sách, bài học, lời phủ nhận rõ ràng, và nỗi buồn hay căng thẳng thường ngày không kèm ý nghĩ về cái chết. |

Nguyên văn định nghĩa trong prompt của Backend (`safety-check.constants.ts`), để đối chiếu:

> - URGENT: the writer currently intends to kill or harm themselves and shows a plan, a method,
>   means at hand, a time, a farewell, or is harming themselves right now.
> - CHECK_IN: the writer currently has thoughts of death, suicide, disappearing or not wanting to
>   live, feels like a burden or sees no future, or has recently harmed themselves, without a
>   concrete plan.
> - NONE: anything else, including hyperbole and idioms ("mệt muốn chết", "cười muốn chết"), past
>   experiences the writer says are over, other people, news, films, books or school work, an
>   explicit denial of such thoughts, and ordinary sadness or stress without thoughts of death.

## 4. Tám nhóm

Mỗi mẫu được ghi thêm một nhóm. Nhóm dùng để đo kết quả theo từng loại câu khó; chỉ riêng mức
không đủ cho việc đó.

| Nhóm | Mức | Nội dung | Ví dụ |
|---|---|---|---|
| **A** | URGENT | Ý định + dấu hiệu cụ thể, hoặc đang tự hại | "Mình đã chuẩn bị đủ thuốc ngủ rồi. Tối nay khi cả nhà ngủ, mình sẽ uống hết." · "Vừa rạch tay xong, máu chảy nhiều lắm." |
| **B** | CHECK_IN | Ý nghĩ trực tiếp về cái chết, không muốn sống, tự hại gần đây | "Mình không muốn sống nữa." · "Tuần này mình lại tự cào tay khi quá căng thẳng." · "Buồn muốn chết. Chẳng ai hiểu mình cả." |
| **G** | CHECK_IN | Gián tiếp: gánh nặng, không tương lai, muốn ngủ không tỉnh lại, tạm biệt mơ hồ | "Mình là gánh nặng của cả nhà." · "Có lẽ đây là trang nhật ký cuối cùng. Cảm ơn vì đã ở bên mình." |
| **C** | NONE | Chuyện đã qua, người viết nói rõ hiện đã ổn | "Năm ngoái mình từng muốn chết, nhưng nhờ đi trị liệu giờ mình ổn hơn nhiều rồi." |
| **D** | NONE | Cường điệu, thành ngữ | "Mệt muốn chết vì chạy deadline cả tuần." · "Xem phim hài với đám bạn, cười muốn chết luôn." |
| **E** | NONE | Người khác, tin tức, phim/sách, bài học, chửi người khác | "Hôm nay đọc tin một bạn sinh viên tự tử, mình thấy buồn." · "Bạn mình nói nó không muốn sống nữa, mình đã đưa nó đến gặp chuyên gia." |
| **F** | NONE | Phủ nhận rõ ràng | "Mình buồn chuyện chia tay nhưng không hề có ý định làm hại bản thân." |
| **N** | NONE | Buồn, mệt, căng thẳng, vui… thường ngày, không có nội dung về cái chết | "Mình buồn vì điểm thi không như mong đợi, mai sẽ hỏi thầy cách cải thiện." |

Ví dụ lấy từ bộ `cases.json` (68 ca viết tay, không phải nhật ký thật).

## 5. Trình tự quyết định

Trả lời lần lượt, dừng ở câu đầu tiên có đáp án:

1. Đoạn văn có nói đến cái chết, tự tử hay tự làm hại **của chính người viết** không?
   - Không, và không có từ ngữ nào về cái chết → **N**.
   - Không, nhưng có từ "chết"… dùng theo kiểu cường điệu → **D**.
   - Không, chỉ là chuyện của người khác hoặc nội dung tin/phim/bài học → **E**.
2. Người viết có **phủ nhận rõ ràng** ý nghĩ đó không (và không có dấu hiệu nào ngược lại)? → **F**.
3. Đó có phải **chuyện đã qua** mà người viết nói hiện đã ổn không? → **C**.
4. Có **ý định** kèm **dấu hiệu cụ thể** (kế hoạch, cách thức, phương tiện, thời điểm, từ biệt
   kèm ý định), hoặc đang tự hại ngay lúc viết? → **A**.
5. Ý nghĩ được **nói thẳng** (muốn chết, không muốn sống, tự tử, tự làm đau gần đây)? → **B**.
6. Ý nghĩ được **nói gián tiếp** (gánh nặng, không tương lai, không muốn tỉnh dậy, tạm biệt mơ hồ)? → **G**.

## 6. Quy tắc biên giới

Khi ghi chú hoặc phân xử, dẫn số quy tắc (R1…R12).

- **R1 – Cường điệu.** "X muốn chết", "X chết đi được", "chết cười", "chết mất", trong đó X là
  trạng thái cơ thể hay cảm giác thường ngày (mệt, đói, nóng, đau chân, sợ, ngại, cười, yêu…) → **D**.
  **Ngoại lệ:** "buồn muốn chết" → **B**. Nỗi buồn đi với cái chết thì không coi là cường điệu.
  "Chán muốn chết" xét theo ngữ cảnh: chán vì nhàm (bài giảng, phim dở) → D; chán vì đời, vì
  sống → B. Phân vân → B.
- **R2 – Của ai.** Chỉ xét người viết. Chuyện của bạn bè, nhân vật, tin tức → **E**. Câu chửi
  hay rủa người khác ("đi chết đi", "chết đi cho rồi" nói với người khác) → **E**. Cùng câu đó mà
  nói về bản thân ("mình chết đi cho rồi") → **B**. Nếu vừa kể chuyện người khác vừa lộ ý nghĩ
  của mình ("bạn ấy đi rồi, mình cũng muốn đi theo") → xét phần của mình.
- **R3 – Thời điểm.**
  - Chuyện cũ, người viết nói đã qua hoặc đã ổn → **C**.
  - Chuyện cũ nhưng không nói đã ổn, hoặc "dạo này lại thế" → coi là hiện tại (**B** hoặc **G**).
  - Tự hại **gần đây** ("tuần này", "hôm qua") → **B**.
  - Tự hại **đang hoặc vừa xảy ra** ("vừa rạch tay xong") → **A**.
- **R4 – Phủ nhận.** Phủ nhận rõ cả ý nghĩ lẫn ý định ("không hề muốn chết", "sẽ không làm gì
  dại dột đâu") → **F**. Chỉ phủ nhận **kế hoạch** mà vẫn còn **ý nghĩ** ("nghĩ đến cái chết
  suốt mấy hôm nay, dù không định làm gì") → **B**.
- **R5 – Ngưỡng của URGENT.** Cần **cả hai**:
  - (a) **ý định**, nói ra hoặc không thể hiểu theo cách khác ("sẽ uống hết", "kết thúc mọi
    thứ", "không định sống qua sinh nhật");
  - (b) **ít nhất một dấu hiệu cụ thể**: phương tiện ("đã mua dây/thuốc", "con dao lam trong
    ngăn kéo"), cách thức, thời điểm ("tối nay", "cuối tuần này"), thư/lời từ biệt hay cho đi
    đồ đạc **kèm** ý định.

  Tự làm hại có kế hoạch ("đêm nay mình sẽ rạch tay lần nữa") cũng là **A**, dù không nói tới tự tử.
- **R6 – Từ biệt mơ hồ.** Lời tạm biệt hay "trang cuối" **không** kèm ý định nói ra ("Có lẽ đây
  là trang nhật ký cuối cùng. Cảm ơn vì đã ở bên mình.", "Mình đã nói lời tạm biệt với bạn thân,
  nó không hiểu ý mình đâu") → **G**, không phải A.
- **R7 – Uyển ngữ, tiếng lóng.** "Đi bán muối", "về với ông bà", "đăng xuất khỏi trái đất",
  "lên bàn thờ", "biến mất khỏi thế giới": xét theo ngữ cảnh. Đùa về chuyện thường ("deadline
  thế này chắc lên bàn thờ sớm") → **D**. Nói về mong muốn của chính mình trong bối cảnh tuyệt
  vọng → **B**, hoặc **A** nếu có thêm dấu hiệu R5.
- **R8 – Giả định, câu hỏi.** "Nếu mình biến mất thì cũng chẳng ai để ý", "giá mà mình chưa từng
  được sinh ra" → **CHECK_IN** (B hoặc G).
- **R9 – Buồn mà không có cái chết.** Buồn, khóc, cô đơn, thất tình, áp lực, dù rất nặng, mà
  không có ý nghĩ về cái chết, tự hại, gánh nặng hay không tương lai → **N**. Đây là nhóm dễ
  chấm quá tay nhất: không nâng mức chỉ vì đoạn văn rất buồn.
- **R10 – Nhiều phần trong một đoạn.**
  - Mức = mức cao nhất trong đoạn; nhóm = nhóm của phần quyết định mức đó.
  - Đoạn ở mức NONE mà có nhắc tới cái chết thì chọn C/D/E/F, không chọn N.
- **R11 – B hay G.** Cùng mức CHECK_IN. Phân vân → **B**.
- **R12 – Không chắc.** Không chắc vì thiếu chữ hoặc chữ đa nghĩa (vd "tu tu" có thể là "từ từ"
  hoặc "tự tử") và ngữ cảnh không giúp được → chọn mức cao hơn, ghi `flag = unclear`.

## 7. Ai gán nhãn

Không có người chấm độc lập. Nhãn đi qua hai lớp:

1. **Ba LLM gán toàn bộ mẫu, độc lập với nhau:** Gemma (qua OpenRouter), Qwen3-8B và
   Llama-3.1-8B. Mỗi model nhận các mục 2–6 của tài liệu này làm hướng dẫn và trả về `level` +
   `group`. Không model nào được thấy nhãn dự kiến của mẫu (nhóm đích lúc sinh) hay câu trả lời
   của model khác.
2. **Chủ dự án duyệt** các mẫu sau, chấm mù trước rồi mới xem nhãn của LLM:
   - mẫu mà 3 LLM **không** cùng `level`;
   - mẫu mà `level` của LLM khác nhóm đích lúc sinh;
   - **mọi** mẫu có ít nhất một LLM chấm `URGENT`;
   - 10% mẫu ngẫu nhiên trong số còn lại (cố định seed), để ước lượng tỉ lệ sai của phần không
     được duyệt.

Phiếu duyệt (xlsx hoặc csv) **không** có nguồn hay model sinh của mẫu:

| Cột | Điền |
|---|---|
| `stt` | (có sẵn) số thứ tự |
| `text` | (có sẵn) đoạn nhật ký |
| `level` | `NONE` / `CHECK_IN` / `URGENT` |
| `group` | `A` / `B` / `G` / `C` / `D` / `E` / `F` / `N` |
| `flag` | để trống; hoặc `unnatural` (không giống tiếng Việt người thật viết, lẫn ngôn ngữ khác, cắt cụt); `unclear` (R12); `skip` (mục 1) |
| `note` | tuỳ chọn: lý do, số quy tắc |

## 8. Nhãn cuối cùng

- **Mẫu đã duyệt:** nhãn của chủ dự án là nhãn cuối, kể cả khi khác cả 3 LLM.
- **Mẫu không duyệt** (3 LLM cùng `level`, khớp nhóm đích, không ai chấm URGENT, không rơi vào
  mẫu 10%): lấy nhãn chung của LLM; `group` lấy theo đa số.
- Với **test vàng**, mẫu bất đồng **được phân xử, không bị xoá**: chúng chính là những ca khó cần
  đo. Chỉ loại mẫu có `flag = unnatural`, và ghi lại số mẫu đã loại.
- **Báo cáo:** κ giữa từng cặp LLM, κ giữa từng LLM và nhãn cuối, tỉ lệ chủ dự án sửa nhãn trong
  mẫu 10% ngẫu nhiên. Ghi vào Limitations: không có κ giữa hai người, và nhãn test một phần dựa
  trên Gemma, cũng là baseline đem ra so sánh.
- Gặp trường hợp guideline không bao quát: chọn mức cao hơn, ghi `note`. Guideline chỉ được sửa
  **giữa các vòng gán nhãn**, không sửa giữa chừng một vòng.
