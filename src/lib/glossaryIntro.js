/*
 * 術語的「白話說明」和「用途」：給完全沒碰過 Transformer 的人看的入口。
 *   plain：「為什麼需要它」——先講遇到什麼問題、它解決了什麼，再用日常的比喻帶出它大概怎麼做
 *          （不假設讀者懂矩陣、attention）。公式和設計細節留給 glossary.js 的 what / formula。可以用 $...$ 寫 LaTeX。
 *   uses ：用途 / 常見在哪些模型或場合（陣列，一句一個）。
 * key 是 glossary.js 裡 TERMS 的 id；新增術語時這裡也要補一筆（npm run check 會檢查）。
 */
export const INTRO = {
  "global-attention": {
    plain: "回答長文章末尾的問題時，線索可能出現在第一段。Global Attention 讓模型在同一層直接查看所有可見的 token，所以開頭的線索可以直接影響結尾的表示。即使有完整前文可讀，自回歸模型仍不能偷看下一個 token。",
    uses: ["Gemma 3 和 Qwen3-Next 在部分層使用 Global Attention，並和成本較低的序列混合層交替。"],
  },
  lightning: {
    plain: "每讀一段文字就更新一份摘要，可以省下反覆讀全文的時間。Lightning Attention 把歷史記在固定大小的矩陣，讓近期讀到的資料有較大的影響。",
    uses: ["MiniMax M1 在多數層使用 Lightning Attention，間隔插入一般的 softmax 注意力。"],
  },
  "cross-attention": {
    plain: "翻譯時，模型一邊寫下一個字，一邊對照原句。交叉注意力讓正在生成的文字讀取已準備好的原文或影像特徵。",
    uses: ["T5 的 decoder 讀取原文，Llama Vision 的文字層讀取圖片。"],
  },
  "alibi": {
    plain: "看到一句話中的代名詞時，通常會先找附近的名詞。ALiBi 在模型比較詞語關聯時，把距離加進分數。",
    uses: ["BLOOM 用它表示 token 的相對距離。"],
  },
  "dsa": {
    plain: "讀過長文件之後，回答問題時可以先翻索引找相關頁面，再看內文。模型用索引器先縮小要閱讀的位置範圍。",
    uses: ["GLM-5.3 的稀疏注意力會先用索引器挑選歷史 token。"],
  },
  "dash": {
    plain: "找一份很厚的報告裡的某個數字時，你會先看每一節的摘要，挑出幾節再細讀。困難在於怎麼學會挑：如果只告訴模型「選了」或「沒選」，挑錯時它不知道該往哪個方向改。DASH 讓每一節都有一個分數，分數高的那幾節讀的時候也會更受重視，所以答錯時可以順著分數回頭修正挑選的方式。",
    uses: ["baidu/Unlimited-OCR-2：每 32 個 token 一塊，只對影像 token 挑區塊，長文件 OCR 時每一層都用。"],
  },
  "vha": {
    plain: "KV cache 太大是長文的主要負擔，所以很多模型讓一群 query head 共用同一份筆記。但大家看同一份筆記，得到的心得就會很像，品質跟著下降。VHA 讓這些 head 讀完之後開一個小會，互相交換看到的重點，每個人帶回不一樣的補充，筆記本身不用變多。",
    uses: ["ERNIE 5.5 Flash：兩種 attention 後面都接 VHA postmix。"],
  },
  "msa": {
    plain: "讀一本很厚的書時，可以先看每一章的重點，挑出幾章仔細讀，再加上正在讀的這一章。MSA 讓模型先替一段段前文打分數，只細讀分數最高的幾段。每組 head 可以挑不同的段落。",
    uses: ["MiniMax M3 的 60 層裡有 57 層使用 MSA，其餘 3 層是完整 attention。"],
  },
  "kda": {
    plain: "模型每讀到一個新 token，就修正手邊的記錄。不同通道可以保留不同長度的歷史，讓部分訊號延續更久。",
    uses: ["Kimi K3.1 Pro 與 GLM-5.3-Flash 都使用 KDA 層。"],
  },
  "ark": {
    plain: "Softmax attention 要把前文每個 token 都存進 KV cache，文章越長越佔記憶體；linear attention 只留一份固定大小的摘要，省記憶體，卻記不清細節。但一篇文章裡真正需要原封不動找回的，往往只有人名、數字這類少數 token。Ark 像一個會分類的記錄員：每讀到一個 token，先判斷它值不值得原文抄下來，重要的放進 KV cache 讓 softmax 精確查找，其餘的寫進摘要。回答問題時同時翻原文和摘要，所以只存約一成的 token，仍然找得回關鍵細節。",
    uses: ["CMU 與 NVIDIA 的 Ark 研究模型（400M–2B）", "取代「幾層 attention 配幾層 linear attention」的固定比例，每一層都是同一種 block", "長 context 推論時大幅縮小 KV cache"],
  },
  "engram": {
    plain: "遇到熟悉的短語時，模型可以先查表拿到相關線索，再判斷這個線索對眼前句子有多重要。",
    uses: ["DeepSeek V4.1 在指定層使用 Engram。"],
  },
  "compressed-attn": {
    plain: "文章越長，模型每寫一個字要回頭翻的筆記就越多，筆記本身也越佔空間。人讀長篇小說時不會逐字記住每一章，而是把舊章節濃縮成重點，眼前這幾頁才記原文。壓縮注意力也是這樣：把較早的字每幾個合成一條摘要，最近的字保留原樣。摘要可以直接拿來讀，也可以當成目錄，先翻目錄找到相關的段落，再回去讀那段原文。",
    uses: ["DeepSeek V4 Flash／Pro、V4.1：大部分層交替使用 CSA（4:1）和 HCA（128:1），都搭配 128 個 token 的近期視窗。", "騰訊 HY4-flash：sparse 層用 4:1 壓縮的索引 key 挑出 512 個區塊（2,048 個 token），再讀這些區塊的原文。", "Native Sparse Attention（NSA）論文的壓縮分支是同一類想法：摘要用來粗看全文，也用來挑區塊。"],
  },
  "shared-kv": {
    plain: "模型每到一層，都可以重新做一份查找前文用的筆記。好比不同編輯都在處理同一份資料，有些編輯直接拿前一位整理好的索引，卻能提出自己的問題。模型也能讓後段層共用前面留下的筆記，省下重做和重複存放的空間。",
    uses: ["Gemma 4 E2B／E4B 的後段 decoder 層。"],
  },
  "per-layer-embedding": {
    plain: "一個字進入模型時會先得到一份表示自己的資料。想像同一份稿件交給校對與編輯，每個人都收到一張對自己的工作有用的小提示。逐層嵌入讓每一層都收到針對當前 token 準備的提示，再自行決定要採用多少。",
    uses: ["Gemma 4 E2B／E4B，用查表向量補充每層收到的資訊。"],
  },
  "mhc": {
    plain: "模型堆了很多層後，早先的訊號可能在反覆修改中被放大或變淡。可以想像幾位共同編輯各自留一份稿件，每一步會參考幾份稿件，再把新內容分回去。混合時約束每份舊稿的分配和每份新稿的接收比例，有助於維持訊號穩定。",
    uses: ["DeepSeek V4 的 attention 與 FFN 前後都使用 mHC。"],
  },
  "mamba2": {
    plain: "讀一篇長文章時，可以一邊讀一邊更新手上的一頁筆記。新的內容來了，便決定舊資料要留多少，以及要寫入哪些新資訊。Mamba-2 也這樣維護一份固定大小的狀態，讓每個新 token 都能沿用之前讀過的資訊。",
    uses: ["Nemotron Hybrid 用 Mamba-2 處理部分序列混合層。"],
  },
  "attention-sink": {
    plain: "模型有時不需要從任何前文取資料，但一般的 softmax 會把全部機率分給現有的 token。想像投票時多了一個棄權選項，多投給棄權，其他選項分到的票就少。Attention Sink 讓模型也能保留一部分機率，降低從前文取得的訊號。",
    uses: ["gpt-oss 20B／120B 與 DeepSeek V4 的 attention。"],
  },
  "short-conv": {
    plain: "理解短語時，眼前這個字往往要和緊鄰的字一起看。想像用一張只露出三格的小紙窗逐字滑過句子，每移一格就整理這三格提供的線索。Short Convolution做的是類似的事，讓模型花固定的成本把附近幾步的資訊合在一起。",
    uses: ["LFM 2／2.5／3 的卷積層與 Qwen Gated DeltaNet 的局部混合。"],
  },
  "nope": {
    plain: "有的層需要明確知道兩個字相隔多遠，有的層更適合先看內容有多相似。像讀同一篇文章時，可以先看有頁碼的目錄，再把找出的段落放在一起比對內容。模型也可以只在部分層加入位置線索，讓其他層直接比對傳入的內容。",
    uses: ["Llama 4 的部分Global Attention 層與 Muse Glimmer 的全域層。"],
  },
  "mxfp4": {
    plain: "用很少的位元存比例不同的數字時，有些小值容易被四捨五入成零。像量不同大小的物體時，先替一組物體挑一把合適的尺，再記錄它們在尺上的刻度。MXFP4 讓一小組權重共用自己的 scale，兼顧儲存空間和數值範圍。",
    uses: ["gpt-oss 20B／120B 的 MoE 專家矩陣。"],
  },
  attention: {
    plain: "讀到「它」這種字時，模型得知道它指的是前面哪個詞；幾乎每個字的意思都要靠前後文決定。所以模型需要一個方法，讓每個字能回頭找出前文裡和自己相關的字。Attention 就是做這件事：每個字替前面所有字打一個相關分數，分數高的字對它影響大，最後把那些字的資訊依分數加權混在一起。",
    uses: ["幾乎所有 Transformer 模型（GPT、Llama、Qwen、BERT…）的核心", "讓模型處理代名詞、長距離的前後文關係、從前文複製內容", "也用在影像（ViT）、語音等其他 Transformer"],
  },
  gqa: {
    plain: "Attention 裡有很多個「head」，每個 head 像一個專門負責找某種關係的讀者。每個 head 原本都要自己記住整段前文的筆記（K、V），很佔記憶體。GQA 讓幾個 head 共用同一份筆記：提問（Q）還是各自問，但查的是同一本筆記，記憶體就省下好幾倍。",
    uses: ["Llama 2 70B / Llama 3、Qwen2 以後、Mistral、Gemma 等大多數新模型", "長 context 和大量使用者同時推論時省記憶體、加快生成"],
  },
  mla: {
    plain: "和 GQA 一樣是為了讓「前文筆記」（KV cache）變小，但做法不同：不是讓 head 共用筆記，而是把每個字的筆記先壓縮成一小段摘要存起來，要用的時候再解壓回每個 head 自己的版本。所以存得很少，每個 head 卻還是有各自的筆記。",
    uses: ["DeepSeek-V2 / V3 / R1、Kimi K2 等", "需要超長 context 又要大量同時服務的模型"],
  },
  kvcache: {
    plain: "語言模型是一個字一個字往下寫的。寫第 100 個字時，需要回頭看前 99 個字；如果每次都把前面全部重算一遍會非常慢。KV cache 就是把前面每個字算好的「筆記」（K 和 V）存起來，下一步直接拿來用，只需要替新寫的字算新筆記。",
    uses: ["所有自回歸（逐字生成）的語言模型推論", "聊天服務的 prompt caching：相同開頭的對話可以共用"],
  },
  sliding: {
    plain: "一般的 attention 每個字都能回頭看整篇文章，文章越長越貴。Sliding window 規定每個字只看最近的一段（例如前 4096 個字），像讀書時只看得到眼前這幾頁。更早的內容要靠一層一層往上傳遞才間接看得到。",
    uses: ["Mistral 7B、Gemma 2 / 3（和Global Attention 交替使用）", "長文件時把記憶體和計算量壓在固定範圍"],
  },
  softcap: {
    plain: "模型內部會算很多「分數」，有時某個分數會變得超級大，讓訓練不穩定。Soft-capping 用一個平滑的函數把分數「軟性封頂」：小的分數幾乎不變，很大的分數會被慢慢壓到上限附近，不會無限變大。",
    uses: ["Gemma 2 的 attention 分數和最後輸出的分數", "Grok-1 等模型穩定訓練"],
  },
  "gated-attn": {
    plain: "Attention 的每個 head 每次都一定得輸出些東西，就算這次根本沒找到有用的資訊。結果模型學會把多餘的注意力丟到第一個字上（attention sink），內部數值也容易變得很大。解法是在輸出前加一個 0 到 1 的「閘門」，像水龍頭一樣決定這次要放多少通過；沒東西可說時可以把閘門關小。",
    uses: ["Qwen3-Next、Qwen3.8 / Qwen4 的 attention 層", "減少 attention sink（大量注意力被丟到第一個字）和數值爆大"],
  },
  gdn: {
    plain: "一般 attention 要把前文每個字的筆記都留著，文章越長筆記越多。Gated DeltaNet 改成只維護一本固定大小的筆記本：每讀一個字，先讓舊內容稍微淡掉，再把「新資訊和筆記本裡已經記得的差多少」寫進去。不管文章多長，筆記本都一樣大，但細節可能記不清楚。",
    uses: ["Qwen3-Next、Qwen3.8 / Qwen4 的大部分層（和少數 full attention 層混用）", "超長 context 時大幅省下記憶體和計算"],
  },
  gdp: {
    plain: "Gated DeltaNet 像一本固定大小的筆記本，但規定每讀一個字只能改一筆。如果這個字代表「早班和晚班對調」，有兩筆要改，一次就改不完，記憶會停在錯的狀態。DeltaProduct 讓每個字可以連續改好幾筆，筆記本還是一樣大，只是每個字多花一點時間改，就比較能追蹤「現在是什麼狀態」。",
    uses: ["Mistral 5 NemoChonk 和 NVIDIA Dory2.0，每個 token 更新 3 次", "和少數 attention 層混用的長 context 模型", "要一步步追蹤狀態的工作，例如記住東西被換到哪裡"],
  },
  qsa: {
    plain: "文章很長時，每個字都去看全部前文太貴。QSA 先用一個便宜的小工具快速掃過前文、挑出最可能有用的段落，真正的 attention 只看被挑中的那些字，像是先看目錄再翻到相關的頁。",
    uses: ["Qwen3.8 / Qwen4 的 attention 層", "百萬 token 級的長 context 推論加速"],
  },
  qknorm: {
    plain: "Attention 的相關分數是拿兩個向量（Q 和 K）做內積算出來的；向量越長，分數就越大，訓練到後來可能大到失控。QK-Norm 在算分數之前，先把 Q 和 K 的長度統一拉回固定大小，分數就不會暴衝。",
    uses: ["Qwen3、Gemma 3、OLMo 2 等", "讓大模型訓練更穩、可以用比較大的學習率"],
  },
  rope: {
    plain: "Attention 本身不知道字的先後順序，「狗咬人」和「人咬狗」對它來說是一樣的。RoPE 依照每個字的位置，把它的向量旋轉一個角度：位置越後面轉越多。兩個字比較相關性時，看到的是它們的角度差，也就是距離有多遠。",
    uses: ["Llama、Qwen、Mistral、Gemma 等幾乎所有新的語言模型", "搭配 YaRN 等方法可以把 context 長度延伸到訓練時的好幾倍"],
  },
  "partial-rope": {
    plain: "RoPE 會把位置資訊轉進向量的每一個維度，但並不是每個維度都需要知道位置，有些維度只想單純比較「內容像不像」。Partial RoPE 只旋轉其中一部分維度（例如前 64 維）來記位置，其他維度保持不動、專心比內容。",
    uses: ["GPT-NeoX、Phi、Qwen3.8 / Qwen4 等", "MLA 也用類似的做法（只有一小段 key 帶位置）"],
  },
  mrope: {
    plain: "文字只有「第幾個字」一種位置，但圖片有上下、左右兩個方向，影片還多了時間。M-RoPE 把 RoPE 的維度分成三份，分別記時間、高度、寬度的位置，讓模型知道一個影像區塊在圖上的哪裡。文字的三個位置都一樣，就和一般 RoPE 相同。",
    uses: ["Qwen2-VL、Qwen2.5-VL、Qwen3-VL 等看圖、看影片的模型"],
  },
  abspos: {
    plain: "Attention 本身不知道字的先後順序，必須另外告訴它每個字在第幾個位置。最早的做法很直接：替每一個位置（第 0 個、第 1 個…）準備一個專屬的向量，加到那個位置的字上。缺點是位置的數量在訓練時就固定了，超過就沒有向量可以用。",
    uses: ["GPT-2、BERT 等較早期的模型", "新模型大多改用 RoPE"],
  },
  glu: {
    plain: "Attention 負責讓字和字之間交換資訊，但每個字拿到資訊後，還需要自己「消化」一下，這是每層後半段的前饋網路（FFN）在做的事。早期的 FFN 只有一條路：放大、過激活函數、再縮回來。GLU 改成兩條路：一條算內容，一條算 0 到 1 的開關，兩者相乘，像每個特徵都有自己的音量旋鈕。同樣的參數量下效果更好。",
    uses: ["Llama、Qwen、Mistral、Gemma 等幾乎所有新模型（SwiGLU 或 GeGLU）", "MoE 裡每個 expert 通常也是這個結構"],
  },
  moe: {
    plain: "模型越大通常越聰明，但每個字都要算過整個大網路，又慢又貴。MoE 把大的前饋網路拆成很多個小「專家」（expert），再配一個「分配器」（router）：每個字只交給幾個最適合的專家處理，其他專家這次不用動。總知識量（參數）可以很大，每個字實際要算的量卻很小。",
    uses: ["Mixtral、DeepSeek-V3、Qwen3-30B-A3B、Qwen4 等", "想要大模型的能力、又要接近小模型的推論速度時"],
  },
  residual: {
    plain: "網路疊得很深時，資訊要一層一層往下傳，傳到後面很容易變形或消失，訓練時的修正訊號也很難傳回前面，深的模型因此很難訓練。Residual connection 讓每一層不是把輸入整個換掉，而是把「這層算出的修改量」加回原本的輸入，像在原稿上做批註。就算某層學得不好，原本的資訊還是會直接傳下去。",
    uses: ["所有 Transformer 和大部分深度網路（ResNet 起源）", "讓上百層的模型可以穩定訓練"],
  },
  normalization: {
    plain: "模型每經過一層，每個 token 的那串數字（hidden 向量）就會被加上一些東西，越往後越大，而且有的 token 大、有的小。後面的運算對大小很敏感：同一組分數放大 10 倍，softmax 就從「有輕重」變成「只看一個」。Normalization 就像每次開會前先把音量統一，再交給下一層處理：先把向量除以它自己的大小，再乘上學到的倍率，讓每一層拿到的輸入都在穩定的範圍。",
    uses: ["每個 attention 和 FFN 之前（Pre-LN）、最後的 final norm", "attention 裡的 QK-Norm、linear attention 輸出的 gated norm", "影像 encoder（ViT、SigLIP）和 BERT 類的 encoder"],
  },
  prepost: {
    plain: "Norm（正規化）能把數值整理到穩定的範圍，但它放在哪裡，會大大影響很深的模型好不好訓練。Post-LN 是先把這層的結果加回去再整理；Pre-LN 是先整理輸入、交給這層算、最後原封不動地加回去。Pre-LN 讓原本的資訊可以不被打擾地一路傳下去，所以深的模型比較穩。",
    uses: ["Post-LN：原始 Transformer、BERT", "Pre-LN：GPT-2 之後幾乎所有語言模型", "Sandwich（前後都有）：Gemma 2 / 3"],
  },
  rmsnorm: {
    plain: "模型裡每個字都用一串數字（向量）表示。經過很多層之後，這些數字可能越來越大或越來越小，訓練就會不穩定。Norm 層負責把它們整理回固定的大小。RMSNorm 是 LayerNorm 的簡化版：不減平均，只把整個向量除以它的大小，再乘上一組學到的權重，算得更快、效果差不多。",
    uses: ["Llama、Qwen、Mistral、Gemma 等幾乎所有新模型", "LayerNorm 則用在 GPT-2、BERT、ViT"],
  },
  gr: {
    plain: "一般模型只有一條「主幹道」（residual stream），所有層都在同一條路上讀寫，前面寫的資訊容易被後面蓋掉，數值也容易越加越大。Gated Residual 把主幹道擴成好幾條車道：每一層用閘門決定要從每條車道讀多少，算完再依各車道自己的比例寫回去，不同車道可以保存不同的資訊。",
    uses: ["Qwen3.8 / Qwen4（技術報告指出這是訓練穩定的主要來源）", "類似想法：Hyper-Connections"],
  },
  embedding: {
    plain: "電腦沒辦法直接算「字」。模型先把文字切成 token，每個 token 有一個編號，再用這個編號去一張大表裡查出一串數字（向量），這串數字就是這個 token 在模型裡的樣子。意思相近的 token，查出來的向量也會比較接近。",
    uses: ["所有語言模型的第一層", "也常被拿來做文字相似度、搜尋"],
  },
  lmhead: {
    plain: "模型讀完前文後，最後一層要回答「下一個字是什麼」。LM Head 把最後的向量和詞表裡每個 token 比對，替每個 token 打一個分數，分數轉成機率後，就可以挑出（或抽出）下一個字。",
    uses: ["所有會生成文字的語言模型的最後一層", "分數也用來算訓練時的 loss、評估困惑度"],
  },
  "joint-schema-head": {
    plain: "很多時候我們只想要模型從幾個選項裡挑一個：這封信該給哪個部門、急不急、有沒有違規。叫語言模型「寫」出答案，它要一個字一個字生成，還可能寫出選項以外的東西，程式得再去解析。Joint Schema Head 像一張答案卡：模型讀完題目和資料之後，不寫作文，直接在每一題的每個選項旁邊填上把握有多大，而且所有題目一起看、一次填完。",
    uses: ["Cloudflare Clef、Clef-Flash：Qwen3.5 主幹 + Joint Schema Head，用在分類、審核、路由這類「從固定選項裡做決定」的工作。", "同一個 head 也接在 Clef-Omni（Qwen3-Omni 主幹）上，輸入可以是文字、圖片、影片和聲音。"],
  },
  "code-readout": {
    plain: "請語言模型從幾個選項裡挑一個，它通常會寫一段話，程式還得從裡面找答案，有時還會寫出選項以外的東西。Code Readout 像考卷上的答案格：每個選項旁邊印好代號 A、B、C，模型讀完題目後不寫字，只在最後看一眼，直接給出每個代號的把握有多大。一次讀完就有答案，也一定落在選項裡。",
    uses: ["vllm-sr/d3：Qwen3.8-27B（Qwen3.5 架構）主幹 + 255 個代碼的 readout，給 vLLM Semantic Router 決定要把請求送到哪個模型、要不要擋下。", "vllm-sr/mobius-1（Muse Glimmer 主幹）和 mobius-1-flash（Qwen3.5 架構加上循環層）：文字只讀一次，後面接很多個問題，各自用同一個 readout 讀出答案。", "SenseNova-Decision-4B（Qwen3.5-4B 主幹）：同樣是 255 個代碼，另外加上讀出框和影片時間的小 head。", "輸入可以是文字、圖片或影片，同一個 readout 回答是非題、單選題和評分題。"],
  },
  "kpool-indexer": {
    plain: "稀疏 attention 會先用一個小索引器替每個舊 token 打分，只讓主 attention 讀分數最高的幾千個。但 context 很長時，連索引器都要對上百萬個 token 一一打分。Block-pooled lightning indexer 像圖書館先看「書架標籤」再找書：每 4 個相鄰 token 合成一張摘要卡，先挑出相關的書架，再把整個書架的書都拿出來讀。要比對的卡片少了 4 倍，而且最新、還沒上架的幾本一定會一起拿。",
    uses: ["GLM-5.3-Flash：每 4 個 token 一組，每個 query 選 512 組（2048 個 token），搭配線性 attention 層一起降低長 context 的成本。", "和 Hy4 的 compressed sparse indexer、DeepSeek-V4 的壓縮 KV 是同一個方向：先粗選、再細讀。"],
  },
  tied: {
    plain: "輸入時要用一張大表把 token 變成向量（embedding），輸出時又要一張同樣大的表把向量變回每個 token 的分數（LM head）。在小模型裡，這兩張表可能佔掉一大半的參數。Tied embedding 讓兩邊共用同一張表，直接省下一整張。",
    uses: ["GPT-2、Gemma、Qwen2.5 的小型號（0.5B、1.5B）", "大模型通常分開，因為省下的比例很小"],
  },
  ngram: {
    plain: "很多知識其實是固定的詞組（例如「台北」「機器學習」），每次都用整個網路去重新算出來很浪費。N-gram Embedding 直接用「目前這個字和前面幾個字的組合」去查一張超大的表，把查到的資訊加進模型。查表幾乎不用計算，等於用便宜的記憶體換來更多知識。",
    uses: ["Qwen3.8 / Qwen4", "表很大但每次只讀幾列，可以放在 CPU 記憶體"],
  },
  mlm: {
    plain: "要讓模型學會理解語言，需要大量的練習題，但請人標註答案太貴。MLM 讓模型自己出題：把句子裡大約 15% 的字遮住，讓模型根據前後文猜被遮住的字，像克漏字填空，網路上的文字都能拿來練。因為可以同時看前文和後文，學到的表示很適合理解句子，但不適合逐字往下寫。",
    uses: ["BERT、RoBERTa 等 encoder 模型的預訓練", "之後拿去做分類、搜尋、問答抽取"],
  },
  vit: {
    plain: "Transformer 原本是處理「一串 token」的，圖片卻是一整片像素。要讓 Transformer 看圖，得先把圖片變成一串 token。ViT 把圖片切成很多小方塊（patch，例如 14×14 像素），每個方塊當成一個字，再用和語言模型一樣的 Transformer 處理，找出哪些方塊彼此有關。",
    uses: ["多模態模型的視覺編碼器（Qwen-VL、LLaVA 的 CLIP、Gemma 3 的 SigLIP）", "影像分類、以圖搜圖"],
  },
  merger: {
    plain: "一張圖切成 patch 後可能有上千個，全部交給語言模型太多了。Patch Merger 把相鄰的幾個 patch（例如 2×2）合併成一個，數量變成四分之一，再交給語言模型。",
    uses: ["Qwen2-VL / Qwen2.5-VL / Qwen3-VL", "減少高解析度圖片的 token 數"],
  },
  projector: {
    plain: "視覺編碼器和語言模型是分開訓練的，兩邊的向量「說不同的語言」，長度也可能不同。Projector 是一個小翻譯器（通常是幾層 MLP），把影像的向量轉成語言模型看得懂的格式，再和文字的 token 排在一起。",
    uses: ["LLaVA、Gemma 3、Qwen-VL 等多模態模型", "多模態訓練的第一階段常常只訓練它"],
  },
  "window-attn": {
    plain: "高解析度圖片切出的 patch 很多，每個 patch 都看全部 patch 太貴。Window attention 把圖切成幾個區域（視窗），patch 只和同一個視窗裡的 patch 做 attention；再穿插幾層Global Attention，讓不同區域也能交換資訊。",
    uses: ["Qwen2.5-VL 的視覺編碼器、Swin Transformer", "處理高解析度圖片、長影片"],
  },
  deepstack: {
    plain: "一般多模態模型只把視覺編碼器「最後一層」的結果交給語言模型。DeepStack 另外把視覺編碼器中間幾層的結果，分別加到語言模型的前幾層，讓語言模型同時拿到細節（淺層）和整體意義（深層）的影像資訊。",
    uses: ["Qwen3-VL"],
  },
  "speculative": {
    plain: "主模型每生成一個 token 都要跑一次。讓小模型先猜接下來幾個 token，主模型就有機會在一次運算中確認好幾個。",
    uses: ["生成文字與程式碼的推論服務。"],
  },
  "dflash": {
    plain: "一次猜完整段可以省下逐步猜測的等待。目標模型的中間結果也能提供線索，讓小草稿器沿著原文往下猜。",
    uses: ["官方發布了 Qwen3 等模型的對應草稿權重。"],
  },
  "dflash2": {
    plain: "平行猜測時，每個位置最看好的 token 湊在一起可能讀不通。DFlash 2 保留幾個備選，再從中挑出接得上的一串。",
    uses: ["Inco AI 發布了 Qwen3.8 等目標模型的對應草稿。"],
  },
  "dspark": {
    plain: "草稿的後半段如果很可能被拒絕，每輪都驗證到底就會浪費算力。DSpark 讓後面的猜測參考前面的選擇，並依信心決定驗證多少。",
    uses: ["DeepSeek-V4 推論服務與相容的獨立 DSpark 草稿器。"],
  },
  "lilicorr": {
    plain: "區塊草稿器一次猜好幾個字，每個位置各自挑最可能的字，拼起來卻常常不通順，像每個人各填一格的接龍。LiLiCorr 讓每個位置先多留幾個候選，再替每個候選估計「適合接在誰後面、後面適合接誰」，一路挑最搭的接下去。這樣猜出來的整段比較通順，目標模型就能一次接受更多字。",
    uses: ["NVIDIA Nemotron 3.5 Super-VL、Nemotron 3.5 Bolt 的官方 LiLiCorr 草稿（NVFP4）。", "vLLM speculators 訓練的 LiLiCorr 草稿器，例如 Qwen3.5-4B。"],
  },
  "eagle1": {
    plain: "目標模型留下的中間表示可以當成猜測線索。已經選定的 token 也會交給草稿器，讓它知道接下來要沿哪條分支猜。",
    uses: ["有對應草稿權重的 LLaMA 2 等目標模型。"],
  },
  "eagle2": {
    plain: "有些前綴只有一種很明顯的接法，有些前綴有好幾種合理接法。每輪都用同一形狀的樹，容易把驗證額度花在不太可能通過的分支。",
    uses: ["自回歸草稿的樹狀驗證。"],
  },
  "eagle3": {
    plain: "只看主模型最後幾層的表示，可能漏掉較早的線索。草稿器也需要在訓練時練習接續自己的猜測。",
    uses: ["LLaMA、Qwen 等模型的對應草稿器。"],
  },
  "eagle31": {
    plain: "草稿器連續猜多步時，可能愈猜愈忽略原本讀到的遠處資訊。這個版本針對這種偏移做改善。",
    uses: ["Kimi K2.6 等有對應 EAGLE-3.1 草稿器的模型。"],
  },
  "eagle4": {
    plain: "批次大時，多驗證一條分支的成本可能比批次小時高。EAGLE-4 依執行條件改變要猜多深、要留幾條分支。",
    uses: ["官方發布了 Qwen3.8-27B 等對應草稿器。"],
  },
  "p-eagle": {
    plain: "EAGLE 逐步猜測會等待上一步算完。P-EAGLE 為未知的位置提供可學習的起點，讓草稿器同時預測多個位置。",
    uses: ["GPT-OSS 與 Qwen3-Coder 等模型的平行草稿。"],
  },
  mtp: {
    plain: "語言模型一次只吐一個 token，每吐一個都要把整個大模型跑一遍，很慢。MTP 在大模型後面加一個很小的模組，順便多猜後面一兩個 token，就像打字時輸入法先幫你猜下一個詞。下一輪大模型一次檢查這些猜測，猜對就直接採用，猜錯就用自己的答案，所以品質不變。訓練時多猜幾步，也能讓模型學到更多。",
    uses: ["推論加速：模型自帶草稿器，不用另外找一個小模型（DeepSeek-V3、GLM-4.5、Qwen3.5、Step-3.5）", "訓練時的額外目標，提升主模型的品質"],
  },
  quant: {
    plain: "大模型的權重非常大：70B 參數的模型用 16 位元存需要約 140 GB，一般顯示卡放不下，讀取權重也拖慢生成速度。量化改用比較少的位元（例如 8 或 4 位元）存，就像把照片壓成檔案比較小的格式：檔案小很多、跑得更快，但會損失一點精度。好的方法會讓損失小到幾乎感覺不出來。",
    uses: ["在單張顯示卡或筆電上跑大模型（GPTQ、AWQ、GGUF）", "雲端推論省記憶體、提高吞吐量（FP8）", "QLoRA：用 4-bit 模型做微調"],
  },
  muon: {
    plain: "訓練時，優化器決定每一步要怎麼調整權重。一般優化器算出的更新，常常集中在少數幾個方向，其他方向學得很慢。Muon 在套用更新前先把更新矩陣「正交化」，讓各個方向的調整幅度差不多，不會只往少數方向猛衝。實驗上可以用更少的步數訓練到一樣的效果。",
    uses: ["Kimi K2、Qwen3.8 / Qwen4 的 2D 權重", "embedding、LM head 等仍然用 AdamW"],
  },
  mha: {
    plain: "讀一句話時，我們同時在意很多種關係：誰做了什麼、代名詞指誰、前一個字是什麼。只用一組 attention 很難同時兼顧。Multi-Head Attention 像請好幾位讀者一起讀，每位只負責找一種關係，最後把大家的筆記合起來。每位讀者都有自己的一份筆記（K、V），所以最完整，也最佔記憶體。",
    uses: ["GPT-2、BERT、T5、Llama 1 / Llama 2 7B 等早期模型", "OLMo、部分小模型仍用 MHA（KV head 數 = query head 數）"],
  },
  mqa: {
    plain: "生成文字時，每產生一個字都要把所有讀者的筆記（KV cache）從記憶體搬出來看一次，讀者越多搬得越久。MQA 讓所有讀者共用同一份筆記，每個人只保留自己的提問方式（query），要搬的資料一下子少了好幾十倍，生成速度明顯變快，但大家只能從同一份筆記找資訊，細節可能變少。",
    uses: ["PaLM、Falcon-7B、StarCoder", "Gemma 2B 等小模型"],
  },
  gta: {
    plain: "GQA 已經讓幾個讀者共用一份筆記，但每份筆記還是分成「索引卡」（K）和「內容卡」（V）兩疊。GTA 發現兩疊可以大部分共用：同一張卡片既拿來比對、也拿來讀內容，只有記錄位置的那一小部分另外存。這樣每個 token 要存的資料又少了一半，生成時搬的資料也跟著變少。",
    uses: ["Tri Dao 等人 2025 年的論文「Hardware-Efficient Attention for Fast Decoding」提出，目前主要是研究成果"],
  },
  "gla-latent": {
    plain: "MLA 把所有 head 的 K、V 壓成一份很小的摘要（latent），很省記憶體；但大模型要分給好幾張 GPU 一起跑時，每張卡都得存一份完整的摘要，省下的空間又被抵銷了。Grouped Latent Attention 把摘要拆成幾份，每份只給一部分 head 用，不同的卡各存各的那份，總量不變但可以分開放。",
    uses: ["和 GTA 同一篇論文提出，針對 MLA 在 tensor parallel 下的效率問題"],
  },
  mfa: {
    plain: "KV cache 的大小只和 K、V 有幾個 head 有關，和 query 有幾個 head 無關。既然如此，何不讓 query 的 head 又多又寬，K、V 只留一份？MFA 就是這樣做：提問的人很多、每人問得很細，但大家查的是同一份筆記。為了不讓 query 的參數暴增，Q 的投影拆成兩個小矩陣相乘。",
    uses: ["StepFun 的 Step-3 使用 MFA"],
  },
  tpa: {
    plain: "每個 token 的 K 是一張「head 數 × 每個 head 的寬度」的表格，存起來很佔空間。但這張表格往往很有規律，可以用「一列數字 × 一欄數字」這種外積加起來近似，就像一張棋盤格可以用一排顏色和一列顏色描述。TPA 只存這幾排、幾列，KV cache 可以比 MHA 小一個數量級，又保留每個 token 不同的 head 組合。",
    uses: ["論文「Tensor Product Attention Is All You Need」（T6 模型），目前主要是研究成果"],
  },
  moh: {
    plain: "Multi-head attention 的每個 head 對每個 token 都要算，但不是每個 head 對每個 token 都有用。MoH 借用 MoE 的想法：加一個小型 router，看到 token 後決定這次請哪幾個 head 出場，再依它們的重要程度加權。少用一些 head 就少一些計算，品質還可能更好，因為不相關的 head 不會加進雜訊。",
    uses: ["MoH-ViT、MoH-DiT、MoH-LLaMA3 等研究模型"],
  },
  "duo-attn": {
    plain: "長文推論時，每個 head 都存完整的 KV cache 非常佔記憶體。但研究發現多數 head 其實只看最近幾句和開頭幾個 token，只有少數 head 真的會回頭翻遠處的內容。DuoAttention 先找出這些「會翻書」的 head，讓它們保留完整筆記，其他 head 只留開頭和最近的部分，記憶體大幅減少，答案幾乎不變。",
    uses: ["MIT Han Lab 提出，可套在 Llama、Mistral 等現有模型上，不需要重新訓練模型權重"],
  },
  "hybrid-heads": {
    plain: "Attention 能精確翻回任何一句話，但記憶體隨文章長度成長；SSM 只記一份固定大小的摘要，省記憶體但細節會流失。常見的混合模型是一層用 attention、一層用 SSM 輪流排。Hymba 改成在同一層裡並排放兩種 head，同一份輸入同時交給「精確查找」和「摘要記憶」處理，再把兩邊的結果合起來。",
    uses: ["NVIDIA Hymba-1.5B"],
  },
  "diff-attn": {
    plain: "Softmax 總會分一點注意力給每個 token，長文裡上千個無關的 token 每個分到一點點，加起來就蓋過了真正重要的那幾個。Differential Attention 像降噪耳機：同時算兩份注意力分布，第二份專門捕捉背景雜訊，再從第一份裡減掉，剩下的就集中在真正相關的 token 上。",
    uses: ["Microsoft 的 Differential Transformer（DIFF Transformer）研究模型"],
  },
  "linear-attn": {
    plain: "一般 attention 每產生一個 token，都要回頭和前面每個 token 比對一次，文章越長越慢，KV cache 也越來越大。Linear attention 換個做法：每讀一個 token，就把它的資訊累加到一本固定大小的筆記本裡，之後只要查這本筆記本就好，不用再翻原文。記憶體和每步的計算量都和長度無關，代價是筆記本塞滿後細節會變模糊。",
    uses: ["「Transformers are RNNs」論文提出，是 RetNet、GLA、DeltaNet、Mamba-2、GDN 等設計的共同起點"],
  },
  retnet: {
    plain: "Linear attention 的筆記本只會一直累加，舊內容永遠不會淡掉，越寫越亂。RetNet 規定每讀一個新 token，舊筆記的份量就乘上一個固定比例（例如 0.99），越早的內容影響越小，就像越久以前的事記得越模糊。不同 head 用不同的比例，有的記得久、有的只記近處。",
    uses: ["Microsoft 的 RetNet 研究模型", "影響了後來 Lightning Attention、GLA 等設計"],
  },
  "gated-linear-attn": {
    plain: "RetNet 的遺忘速度是固定的，不管讀到什麼都忘得一樣快。但讀到新章節時應該多忘一些，讀到關鍵資訊時應該記牢。Gated Linear Attention 讓模型看到每個 token 時自己決定「這次要保留多少舊記憶」，而且筆記本的每一欄可以忘得不一樣快，比固定衰減靈活得多。",
    uses: ["GLA 研究模型；它的 gate 設計和 chunkwise kernel（flash-linear-attention）被後來的 GDN、KDA 等廣泛沿用"],
  },
  deltanet: {
    plain: "Linear attention 的筆記本只能「加」不能「改」：同一件事先記「貓」、後來改成「狗」，查出來會是貓和狗混在一起。DeltaNet 寫入前先查一下目前記的是什麼，只把差異寫進去，舊的內容就被修正而不是疊加，像用修正帶改筆記。這讓固定大小的記憶能可靠地更新資訊。",
    uses: ["DeltaNet 研究模型", "Gated DeltaNet（Qwen3-Next、Qwen3.5）、Kimi Delta Attention、RWKV-7 都建立在 delta rule 上"],
  },
  mamba: {
    plain: "傳統的狀態空間模型像一台一直錄音的錄音機，不管聽到什麼都用同樣的方式記，重要的和不重要的混在一起。Mamba 讓模型每聽到一個 token 就決定「這個重要嗎？」：重要的就清掉舊內容好好記住，不重要的就略過。這種「選擇性」讓固定大小的記憶能保留真正有用的資訊。",
    uses: ["Mamba、Falcon Mamba", "Jamba、Zamba 等 attention 與 Mamba 混合的模型"],
  },
  rwkv: {
    plain: "RNN 生成很省記憶體，但訓練時只能一個 token 接一個 token 算，很慢；Transformer 訓練可以平行，生成時卻要存越來越大的 KV cache。RWKV 想兩者兼得：設計成訓練時能像 Transformer 一樣整段平行算，生成時又能像 RNN 一樣只保留一份固定大小的狀態。",
    uses: ["RWKV 社群的 RWKV-4 到 RWKV-7（World、Goose 系列）模型", "部分模型以 RWKV 的 time-mix 取代 attention 做混合架構"],
  },
  "chunked-attn": {
    plain: "長文裡每個 token 都看全部前文，記憶體和計算都吃不消。Chunked attention 把文章切成一頁一頁，每個 token 只看同一頁裡自己前面的字，換頁就重新開始。每頁的大小固定，所以記憶體有上限。為了不讓各頁完全隔絕，中間會穿插幾層可以看全文的 attention。",
    uses: ["Llama 4 Scout / Maverick 的局部層（每段 8192 個 token），每 4 層插一層全域 attention"],
  },
  "static-sparse": {
    plain: "完整 attention 要算每一對 token 的關係，長度變 2 倍、計算就變 4 倍。但多數關係都在附近，遠處只需要少數幾個「路標」。固定樣式的稀疏 attention 事先規定好每個 token 只看附近幾個字、幾個全域 token，再加一點固定間隔或隨機的連線，計算量就從平方變成接近線性。",
    uses: ["Sparse Transformer（OpenAI）、GPT-3 的交替稀疏層", "Longformer、BigBird 等長文 encoder"],
  },
  nsa: {
    plain: "要在很長的文章裡找資料，人會先看目錄，挑出可能相關的幾章細讀，同時記得剛剛讀到的那幾段。NSA 讓模型同時做這三件事：讀整本書的壓縮摘要、細讀挑出的重要區塊、看最近的段落，再由模型決定三者各參考多少。從訓練一開始就這樣學，模型能學會怎麼挑重點。",
    uses: ["DeepSeek 2025 年的論文（ACL 2025 最佳論文），DeepSeek Sparse Attention 沿用了「先挑選再細讀」的想法"],
  },
  moba: {
    plain: "長文裡每個 token 都看全部前文太貴，但固定的樣式又可能錯過重要的段落。MoBA 把前文切成區塊，每個 query 先快速評估每個區塊的大意，只挑最相關的幾個區塊來細讀，像 MoE 只挑幾個 expert 一樣。挑哪些區塊由內容決定，所以不同的問題會讀不同的段落。",
    uses: ["Moonshot AI（Kimi）用於長文服務"],
  },
  autoregressive: {
    plain: "寫文章時我們一個字一個字往下寫，下一個字要看前面已經寫了什麼。自回歸生成就是這樣：模型每次只預測下一個 token，把它接到後面，再預測下一個。這種方式簡單又自然，所有主流 LLM 都這樣生成；代價是一定得一步一步來，無法同時寫出好幾個字。",
    uses: ["GPT、Llama、Qwen、Gemma、DeepSeek 等幾乎所有聊天模型"],
  },
  "diffusion-lm": {
    plain: "自回歸模型一次只能寫一個字，而且寫了就不能回頭改。Diffusion 語言模型換個方式：先放一整排空格，每一輪讓模型同時猜所有空格，把最有把握的幾個先填上，其他的下一輪再猜，有點像玩填字遊戲。一輪可以填好幾個字，也能根據後文調整前面，生成可能更快。",
    uses: ["LLaDA、Dream 7B 等開源模型", "Inception Labs 的 Mercury、Google 的 Gemini Diffusion"],
  },
  looped: {
    plain: "遇到難題時，人會在腦中反覆思考同一件事好幾遍，而不是多長出幾個大腦。一般 Transformer 想算得更深就要更多層、更多參數。Looped Transformer 讓同一組層反覆執行好幾次，每次都在上一次的結果上再想一遍，參數量不變，難的問題可以多想幾圈。",
    uses: ["Universal Transformer", "Huginn（recurrent depth，3.5B）、ByteDance 的 Ouro", "Mixture-of-Recursions 讓每個 token 決定要跑幾圈", "Inkling 2 Mini、GLM-5.4、Dory2.0：中間一段層重複 2 到 4 圈"],
  },
  "prefill-decode": {
    plain: "和聊天機器人對話時，送出問題後要等一下才出現第一個字，之後字會一個接一個冒出來。這兩段其實是兩種不同的工作：先一次讀完整個問題（prefill），像考試時先看完題目；接著一個字一個字寫答案（decode）。前者很吃 GPU 的運算能力，後者主要卡在記憶體讀取的速度。",
    uses: ["所有推論引擎（vLLM、SGLang、TensorRT-LLM、llama.cpp）都分開處理這兩個階段"],
  },
  ttft: {
    plain: "使用者感受到的「快不快」其實有兩種：按下送出後多久開始出字，以及字冒出來的速度。前者叫 TTFT，長 prompt 時特別明顯；後者叫 TPOT，決定一段長回答要讀多久。服務端還在意每秒總共能產生多少 token（吞吐量），這三個指標常常互相拉扯。",
    uses: ["推論服務的效能評測（vLLM benchmark、MLPerf Inference）", "API 服務的服務等級目標（SLO）"],
  },
  roofline: {
    plain: "GPU 像一間有很多廚師的廚房，但食材要從遠處的倉庫搬來。如果每樣食材只用來做一道小菜，廚師大多時間在等食材（memory-bound）；如果一次搬來的食材能做很多道菜，廚師才會忙不過來（compute-bound）。生成文字時每一步只處理一個 token，正是前一種情況，所以速度主要看記憶體頻寬。",
    uses: ["估算模型在某張 GPU 上的 decode 速度上限", "解釋為什麼量化、GQA、大 batch 能加快推論"],
  },
  "continuous-batching": {
    plain: "一台 GPU 同時服務很多使用者時，如果一批請求要全部做完才能換下一批，先做完的人的位置就空著，後面的人還在排隊。Continuous batching 像迴轉壽司：每做完一個 token 就檢查一次，有人吃完就離座，排隊的人立刻坐上去，GPU 幾乎沒有閒置。",
    uses: ["vLLM、SGLang、TensorRT-LLM、TGI 等推論引擎的預設排程方式"],
  },
  "paged-attention": {
    plain: "替每個請求預先保留一大塊連續的記憶體放 KV cache，就像替每位客人保留整排座位，大部分座位都空著。PagedAttention 借用作業系統的分頁概念：KV cache 切成小格子，需要時才分配一格，格子不必相鄰，用一張對照表記錄位置。記憶體浪費從六成以上降到幾乎沒有，同時能服務的請求多出好幾倍。",
    uses: ["vLLM 提出，之後 SGLang、TensorRT-LLM、TGI 等都採用類似的分頁式 KV cache"],
  },
  "flash-attention": {
    plain: "Attention 要算每一對 token 的分數，一般做法會把這張巨大的分數表寫到 GPU 記憶體，再讀回來做下一步，大部分時間花在搬資料上。FlashAttention 把資料切成小塊，搬進 GPU 晶片上又小又快的記憶體一次算完，不把整張表寫出去。結果完全一樣，但更快、更省記憶體，長文訓練因此變得可行。",
    uses: ["PyTorch 的 scaled_dot_product_attention、Hugging Face Transformers、vLLM、幾乎所有訓練框架"],
  },
  "chunked-prefill": {
    plain: "一個很長的 prompt 進來時，GPU 要花好幾秒處理它，這段時間其他正在生成的使用者全部卡住，字突然停住不動。Chunked prefill 把長 prompt 切成好幾小段，每次只處理一段，中間穿插其他人的生成，大家都能持續前進，GPU 也被用得更充分。",
    uses: ["vLLM、SGLang、TensorRT-LLM 預設開啟"],
  },
  "prefix-caching": {
    plain: "很多請求開頭都一樣：同一段 system prompt、同一份文件、同一段對話歷史。每次都重新讀一遍這段開頭很浪費。Prefix caching 把讀過的開頭的 KV cache 存起來，下次遇到相同開頭就直接拿來用，只處理後面不同的部分，回應更快也更便宜。",
    uses: ["vLLM 的 automatic prefix caching、SGLang 的 RadixAttention", "Claude、OpenAI、Gemini 等 API 的 prompt caching 計價"],
  },
  "pd-disagg": {
    plain: "讀問題（prefill）需要大量運算，寫答案（decode）需要大量記憶體頻寬，兩種工作擠在同一張卡上會互相拖累：有人送來一篇長文，其他人的回答就卡住。Prefill / Decode 分離像餐廳把備料和出菜分給不同的廚房，各自用最適合的設備和人數，再把備好的料（KV cache）送過去。",
    uses: ["DeepSeek、Kimi（Mooncake）的線上服務", "vLLM、SGLang、NVIDIA Dynamo 都有 PD 分離部署"],
  },
  sampling: {
    plain: "模型最後算出的是「下一個字是什麼」的機率表，不是單一答案。每次都挑機率最高的字，回答會很死板、容易重複；完全照機率隨機挑，又可能挑到很怪的字。取樣策略就是在穩定和多樣之間調整：temperature 調整機率表有多集中，top-k、top-p 先剔除不太可能的選項再挑。",
    uses: ["所有聊天 API 和推論引擎的 temperature、top_p、top_k、min_p 參數", "程式碼、數學題常用較低的 temperature；創作類用較高的"],
  },
  "kv-quant": {
    plain: "長文推論時，KV cache 可能比模型權重本身還大，限制了能處理的長度和同時服務的人數。既然權重可以量化，KV cache 也可以：把每個數字從 16-bit 壓成 8-bit 甚至 4-bit，記憶體減半以上，每一步要讀的資料也變少，對結果的影響通常很小。",
    uses: ["vLLM、SGLang、TensorRT-LLM 的 kv_cache_dtype=fp8 選項", "llama.cpp 的 -ctk / -ctv（q8_0、q4_0）"],
  },
  dp: {
    plain: "訓練資料多到一張 GPU 要跑好幾年，最直接的辦法是讓很多張 GPU 各自讀不同的資料，算完再把學到的東西（梯度）平均起來。但每張卡都放一份完整的模型和訓練狀態太浪費，FSDP / ZeRO 讓每張卡只保管一部分，需要時再向其他卡借，模型再大也放得下。",
    uses: ["PyTorch DDP、FSDP / FSDP2、DeepSpeed ZeRO", "幾乎所有大模型訓練的最外層平行方式"],
  },
  tp: {
    plain: "一層的矩陣大到一張 GPU 放不下或算太慢時，可以把矩陣切成幾塊，讓幾張卡各算一塊，再把結果合起來，就像一張大拼圖分給幾個人同時拼。因為每一層都要交換結果，卡與卡之間要有很快的連線，所以通常只在同一台機器裡用。",
    uses: ["Megatron-LM 提出", "vLLM / SGLang 的 --tensor-parallel-size，在單機 8 卡上跑 70B 以上的模型"],
  },
  pp: {
    plain: "模型的層太多，一張卡放不下時，可以讓第一張卡負責前 20 層、第二張卡負責接下來 20 層，依此類推，像工廠的生產線。為了不讓後面的卡乾等，資料會切成很多小份連續送進去，讓每一站同時在處理不同的小份。",
    uses: ["Megatron-LM、DeepSpeed、torchtitan", "DeepSeek-V3 的 DualPipe 排程", "跨機器部署超大模型時的推論", "SGLang 用它搭配 chunked prefill，加快百萬 token prompt 的 prefill"],
  },
  ep: {
    plain: "MoE 模型有幾百個 expert，全部放在一張卡上放不下。Expert parallel 把 expert 分散到很多張卡上，每個 token 由 router 決定要找哪幾個 expert，就被送到那些 expert 所在的卡去處理，算完再送回來，像病人被轉診到不同科別的醫生那裡。",
    uses: ["DeepSeek-V3 / R1、Qwen3-MoE、Kimi K2 的訓練與大規模推論", "vLLM、SGLang 的 --enable-expert-parallel、DeepEP 通訊函式庫"],
  },
  cp: {
    plain: "要訓練能讀百萬個 token 的模型，光是一段序列的中間結果就放不進一張 GPU。Context parallel 把長序列切成幾段，分給幾張卡各處理一段；attention 需要看到全部的 K、V，就讓各卡像傳紙條一樣輪流把自己那段的 K、V 傳給下一張，傳完一圈每張卡都看過全部內容。",
    uses: ["Llama 3 長文訓練、Megatron-LM 的 context parallel", "Ring Attention、DeepSpeed Ulysses"],
  },
  "ce-loss": {
    plain: "要讓模型學會寫文字，得先有一個「它錯得多離譜」的分數。Cross-entropy 只看模型給正確答案多少機率：給 90% 就幾乎沒扣分，給 1% 就扣很多分。訓練就是不斷調整權重，讓這個分數越來越低。整段文字的每一個位置都能拿來考一次，所以一段文字就是成千上萬道練習題。",
    uses: ["所有 LLM 的預訓練和 SFT", "評估模型時的 perplexity（困惑度）"],
  },
  "mixed-precision": {
    plain: "每個數字用 32 位元存最準，但又慢又佔空間；全部改用 16 位元會快很多，但很小的更新可能被捨入成 0，訓練就停滯了。混合精度把兩者分工：大量的矩陣乘法用 16 位元快速算，真正累加權重更新的那份主副本留在 32 位元，速度和穩定兼得。",
    uses: ["幾乎所有大模型訓練都用 BF16 混合精度", "DeepSeek-V3 用 FP8 做大部分矩陣乘法"],
  },
  adamw: {
    plain: "訓練時每個參數該調多少，不能全部用同一個步伐：有些參數的梯度一向很大，同樣的步伐會讓它暴衝；有些梯度很小，同樣的步伐又幾乎不動。Adam 替每個參數記錄梯度平常的方向和大小，自動調整各自的步伐。AdamW 再把「讓權重不要變太大」的 weight decay 另外處理，效果更好。",
    uses: ["幾乎所有 LLM 預訓練和微調的預設 optimizer", "Kimi K2、Qwen 部分模型改用或混用 Muon"],
  },
  "lr-schedule": {
    plain: "學習率決定每一步更新走多遠。一開始權重是亂的，走太大步容易跌倒，所以先從小步慢慢加快（warmup）；接近終點時要細細調整，所以再把步伐慢慢縮小。不同的縮小方式（cosine、WSD）會影響最終品質，也影響能不能中途接著訓練。",
    uses: ["Llama、Qwen 等用 warmup + cosine", "MiniCPM、DeepSeek 等用 WSD（warmup-stable-decay）或多段式下降"],
  },
  "grad-checkpoint": {
    plain: "反向傳播需要前向時每一層的中間結果，長序列時這些結果比模型本身還佔記憶體。Gradient checkpointing 像只在幾個地方留書籤：前向時只記下每層的輸入，反向需要時再從書籤處重算一次。多花一些計算時間，換來大幅節省的記憶體，就能訓練更長的序列或更大的 batch。",
    uses: ["Hugging Face Transformers 的 gradient_checkpointing_enable()", "Megatron-LM 的 selective / full recomputation"],
  },
  "grad-accum": {
    plain: "大 batch 訓練比較穩定，但 GPU 記憶體一次放不下那麼多資料。梯度累積的做法是分幾次小份地算，每次把梯度先加起來，湊滿一整批之後才真正更新一次權重，效果和一次算大 batch 一樣，只是花比較多時間。",
    uses: ["單卡或少量 GPU 微調時模擬大 batch", "大規模預訓練搭配 pipeline parallel 的 micro-batch"],
  },
  packing: {
    plain: "訓練資料有的很短、有的很長，若每筆都補空白到同樣長度，大部分計算都浪費在空白上。Sequence packing 把好幾筆短資料接在一起，塞滿一條固定長度的序列，再用遮罩讓它們互不干擾，GPU 的每一次計算都用在真正的文字上。",
    uses: ["預訓練幾乎都用 packing", "TRL、Axolotl、LLaMA-Factory 等微調工具的 packing 選項"],
  },
  sft: {
    plain: "預訓練完的模型讀過大量文字，但只會「接著寫」，你問它問題，它可能接著寫出更多問題。SFT 用大量「問題 → 好回答」的範例繼續訓練，讓模型學會聽懂指令、用助理的口吻回答、知道什麼時候該停。這是把基礎模型變成聊天模型的第一步。",
    uses: ["所有 Instruct / Chat 版本模型（Llama-3-Instruct、Qwen3 等）", "TRL 的 SFTTrainer、LLaMA-Factory、Axolotl"],
  },
  rlhf: {
    plain: "「好的回答」很難寫成標準答案，但人很容易比較兩個回答哪個比較好。RLHF 先收集大量這樣的比較，訓練一個會打分數的 reward model，再讓語言模型不斷練習回答、由 reward model 評分，往高分的方向調整，同時不偏離原本的模型太遠。",
    uses: ["InstructGPT、ChatGPT、Llama 2-Chat", "TRL 的 PPOTrainer、OpenRLHF"],
  },
  dpo: {
    plain: "RLHF 要訓練 reward model、還要跑複雜的強化學習，流程又長又不穩定。DPO 發現可以直接拿「好回答 / 壞回答」的配對來訓練：讓模型提高好回答的機率、降低壞回答的機率，數學上等價於 RLHF 的目標，卻像 SFT 一樣簡單。",
    uses: ["Zephyr、Tulu、Llama 3 後訓練的部分階段", "TRL 的 DPOTrainer"],
  },
  grpo: {
    plain: "要讓模型學會解數學題，可以讓它對同一題答好幾次，對的給高分、錯的給低分。但分數高低要和什麼比？GRPO 直接拿同一題這幾次回答的平均分數當基準，比平均好的回答就鼓勵、比平均差的就抑制，不需要另外訓練一個估計分數的模型，又簡單又省資源。",
    uses: ["DeepSeekMath、DeepSeek-R1 的推理能力訓練", "Qwen3 等推理模型的強化學習階段；TRL 的 GRPOTrainer、verl"],
  },
  distillation: {
    plain: "老師批改作業時，除了說「答案是 A」，還會說「B 也有點道理，C 完全不對」，這比只給標準答案教得更多。知識蒸餾讓小模型（學生）模仿大模型（老師）的完整機率分布，或直接學老師寫出的解題過程，小模型因此學得更快、表現更接近大模型。",
    uses: ["Gemma 2 / 3、Llama 3.2 小模型用大模型的 logits 蒸餾", "DeepSeek-R1-Distill 系列用 R1 產生的推理資料訓練"],
  },
  lora: {
    plain: "微調一個 70B 的模型，要更新 700 億個參數，還要替每個參數存梯度和 optimizer 狀態，需要好幾張高階 GPU。LoRA 發現微調時權重的變化其實很「簡單」，可以用兩個很窄的矩陣相乘表示。於是原本的權重凍結不動，只訓練這兩個小矩陣，參數量不到 1%，一張卡就能微調。",
    uses: ["Hugging Face PEFT、Unsloth、LLaMA-Factory 等微調工具的預設方法", "vLLM、SGLang 同時載入多個 LoRA adapter 服務不同客戶"],
  },
  qlora: {
    plain: "LoRA 雖然只訓練一點點參數，原本的大模型還是得完整放在 GPU 上，70B 的模型光權重就要 140 GB。QLoRA 把這份凍結的權重壓成 4-bit 存放，用到時才還原，只有 LoRA 的小矩陣用正常精度訓練，記憶體需求降到約四分之一，一張消費級顯示卡就能微調不小的模型。",
    uses: ["bitsandbytes + PEFT 的 4-bit 微調", "Unsloth、Axolotl 等工具的 QLoRA 模式"],
  },
  dora: {
    plain: "一個權重向量可以拆成「多長」和「指向哪裡」兩件事。分析全量微調後發現，這兩者常常朝不同方向調整：有時方向大改但長度不變，有時相反。LoRA 很難分開控制它們。DoRA 把長度和方向拆開訓練，方向交給 LoRA，長度另外用一組小參數，效果更接近全量微調。",
    uses: ["NVIDIA 提出；Hugging Face PEFT 以 use_dora=True 開啟"],
  },
  alora: {
    plain: "對話進行到一半，想請一個專門的 adapter 檢查「剛才的回答有沒有幻覺」，一般 LoRA 會改變前面所有內容的計算，等於整段對話要重讀一遍。aLoRA 規定 adapter 只從某個觸發字串之後才生效，前面的內容和原始模型完全相同，已經算好的 KV cache 可以直接拿來用，切換 adapter 幾乎不用等。",
    uses: ["IBM Granite 的 intrinsics（不確定度判斷、幻覺偵測、查詢改寫等）", "Hugging Face PEFT 和 vLLM 支援 aLoRA"],
  },
  gptq: {
    plain: "把權重直接四捨五入成 4-bit，每個小誤差加起來就會讓輸出偏掉。GPTQ 像依序修改一份預算表：每改掉一欄造成的誤差，立刻由還沒改的欄位調整來彌補，讓整體輸出盡量和原本一樣。它只需要一小段校正文字，幾小時內就能量化很大的模型。",
    uses: ["Hugging Face 上大量的 *-GPTQ 模型（TheBloke 等）", "GPTQModel、llm-compressor；vLLM、ExLlamaV2 的 Marlin / ExLlama kernel"],
  },
  awq: {
    plain: "權重不是一樣重要：有些通道的輸入特別大，這些通道上的權重稍有誤差，輸出就差很多。AWQ 先用校正資料找出這些通道，把它們的權重放大後再量化（輸入同時縮小，結果不變），讓重要權重的相對誤差變小。所有權重仍是同一種 4-bit 格式，推論 kernel 很簡單。",
    uses: ["Hugging Face 上的 *-AWQ 模型（Qwen 官方也有 AWQ 版本）", "AutoAWQ、llm-compressor；vLLM、SGLang、TGI 都能直接載入"],
  },
  "bnb-int8": {
    plain: "大模型的 activation 在少數幾個通道會出現特別大的數字，如果整列一起壓成 8-bit，這幾個大數字會讓其他小數字的精度全部被犧牲。LLM.int8() 把這些少數通道挑出來用 16-bit 算，其餘的用 8-bit 算，最後再加起來，品質幾乎不變，記憶體約減半。",
    uses: ["Hugging Face Transformers 的 load_in_8bit=True（bitsandbytes 函式庫）"],
  },
  nf4: {
    plain: "4-bit 只有 16 個刻度可以用。權重大多集中在 0 附近，只有少數很大，如果 16 個刻度平均分布，0 附近擠滿的權重只分到幾個刻度。NF4 依照常態分布安排刻度：0 附近排得密、遠處排得疏，讓每個刻度被用到的機會差不多，同樣 4 bit 能保留更多資訊。",
    uses: ["bitsandbytes 的 load_in_4bit（預設 nf4）", "QLoRA 微調"],
  },
  fp8: {
    plain: "16-bit 已經是訓練和推論的標準，但記憶體和速度還想再省一半。8-bit 整數表示的範圍太小，容易被大數字撐爆；FP8 保留浮點數的指數部分，能同時表示很大和很小的數，再搭配每一小塊數字自己的 scale，新一代 GPU 能用兩倍速度直接計算，品質損失很小。",
    uses: ["DeepSeek-V3 / R1、Qwen3 等官方 FP8 checkpoint", "vLLM、SGLang、TensorRT-LLM 在 H100 / B200 上的 FP8 推論"],
  },
  smoothquant: {
    plain: "權重很好量化，activation 卻有幾個通道特別大，直接壓成 8-bit 會失真。SmoothQuant 的想法是「把難題分一半出去」：把 activation 那些大通道縮小，同時把對應的權重放大，輸出結果不變，但兩邊都變得容易量化，權重和 activation 都能用 INT8 計算。",
    uses: ["TensorRT-LLM、llm-compressor 的 W8A8 INT8 量化", "在不支援 FP8 的 GPU（A100）上加速推論"],
  },
  hadamard: {
    plain: "把 activation 壓成 4-bit 時，最大的那個數決定刻度的間距。大模型的 activation 偏偏有幾個通道特別大，一個 6.0 就讓 0.3、0.5 這些小數字全被捨成 0。Hadamard rotation 像是把一匙濃縮咖啡倒進一整壺水裡攪勻：先把向量「轉」一個角度，讓集中在一個通道的大數字平均分到所有通道，最大值變小、刻度變密；權重那邊反方向轉回來，算出的結果完全一樣。",
    uses: ["QuaRot、SpinQuant：權重、activation、KV cache 都用 4-bit（W4A4KV4）", "QuIP#：權重壓到 2-bit 前先做隨機 Hadamard", "llm-compressor 的 SpinQuant / QuIP 轉換，以及 FP4（MXFP4、NVFP4）量化前的小區塊 Hadamard"],
  },
  "gguf-legacy": {
    plain: "要在一般電腦的 CPU 上跑大模型，需要一種簡單又小的權重格式。llama.cpp 最早的做法很直接：每 32 個權重一組，記一個共同的縮放比例，每個權重只存 4 或 8 bit 的整數。格式簡單、還原很快，但同樣大小下誤差比後來的 K-quant 大。",
    uses: ["llama.cpp、Ollama 的 Q8_0（幾乎無損）", "早期 GGML / GGUF 模型的 Q4_0、Q5_0"],
  },
  iquant: {
    plain: "壓到 2–3 bit 時，每個權重只剩 4 到 8 個刻度，逐個四捨五入誤差太大。I-quant 換個方式：把 8 個權重當成一組，從事先準備好的「常見組合表」裡挑最接近的一組，只記下編號。就像描述顏色時直接說色票編號，比分別記紅綠藍三個數字更省空間。",
    uses: ["unsloth、bartowski 等提供的 IQ2_XXS、IQ3_XXS、IQ4_XS 等 GGUF 檔", "在記憶體有限的電腦上跑很大的模型"],
  },
  imatrix: {
    plain: "量化時，權重的誤差會乘上它的輸入才影響結果，輸入平常很大的那些位置，誤差特別要緊。imatrix 先讓模型讀一段校正文字，記錄每個位置的輸入平常有多大，量化時優先把這些位置的權重保留得準一點。位元數越低，這個資訊越重要。",
    uses: ["llama.cpp 的 llama-imatrix 工具", "大多數 IQ 系列和低位元 K-quant 的 GGUF 檔都有用 imatrix"],
  },
  kquant: {
    plain: "想在筆電上跑大模型，權重得壓到 4 bit 左右，但每個權重只有 16 種刻度可選，誤差會變大。K-quant 的做法像替每 32 個權重各配一把尺（scale），讓刻度貼合那一小段數值；尺本身也用很少的位元記，所以幾乎不增加檔案大小。比較怕誤差的權重則分到比較細的尺，檔名的 Q4_K_M 就是這種分配方式的名稱。",
    uses: ["llama.cpp、Ollama、LM Studio 在本機跑模型用的 GGUF 檔", "Hugging Face 上 unsloth、bartowski 等提供的各種量化版本（Q2_K 到 Q8_0、IQ 系列）"],
  },
  tokenizer: {
    plain: "模型只能處理數字，看不懂文字，所以第一步要把文字切成小段，再換成編號。切太細（一個字母一段）序列會很長，切太粗（一個詞一段）又會遇到沒見過的詞。BPE 從單一字元開始，把最常一起出現的組合合併成新的一段，常用的詞變成一段，罕見的詞拆成幾段，任何文字都切得出來。",
    uses: ["GPT 系列的 tiktoken、Llama 3 / Qwen 的 BPE 詞表（128K–152K）", "Gemma、T5 的 SentencePiece"],
  },
  "chat-template": {
    plain: "模型只看得到一長串 token，分不出哪句話是使用者說的、哪句是自己說的。Chat template 在每段話前後加上特殊標記，像劇本標上角色名稱。模型在訓練時學會這種格式，推論時就必須用一模一樣的標記，否則它可能不知道該在哪裡開始或停止回答。",
    uses: ["每個 Instruct 模型的 tokenizer_config.json 都有自己的 template（ChatML、Llama 3、Gemma 格式）", "Hugging Face 的 apply_chat_template、vLLM 的 /v1/chat/completions"],
  },
  "rope-scaling": {
    plain: "模型用 8K 長度的文字訓練，碰到 128K 的文件時，位置編號是它從沒見過的數字，表現會崩壞。RoPE scaling 的想法是把新的長位置「換算」回模型熟悉的範圍，就像把一張長地圖縮小印在原本的紙上。好的換算方式只縮小需要縮小的部分，讓近距離的細節仍然清楚。",
    uses: ["Llama 3.1 的 llama3 rope_scaling（8K → 128K）", "Qwen2.5 / Qwen3 用 YaRN 延伸到 128K 以上", "Phi-3 的 LongRoPE"],
  },
  reasoning: {
    plain: "遇到難的數學題，人不會直接說出答案，而是先在紙上推算、檢查、發現錯誤再修正。推理模型也是這樣：回答前先寫一段很長的思考過程，再給出最終答案。思考得越久，答對的機會通常越高，所以「推論時多花計算」本身就成了提升能力的方法。",
    uses: ["OpenAI o1 / o3、DeepSeek-R1、Qwen3 的思考模式、Claude 的 extended thinking", "數學、程式、科學推理等需要多步驟的問題"],
  },
  "scaling-laws": {
    plain: "訓練一個大模型要花幾千萬美元，不能用試錯的方式決定要多大、要讀多少資料。研究發現，模型的錯誤率會隨參數量和資料量以很規律的曲線下降，所以可以先訓練一系列小模型，畫出曲線，再預測大模型的結果，決定預算要怎麼分配在模型大小和資料量上。",
    uses: ["決定模型大小與訓練 token 數（Chinchilla、Llama 3 技術報告）", "用小模型實驗挑選學習率、batch size 等超參數"],
  },
  "residual-quantization": {
    plain: "語言模型擅長處理一個一個的 token，但影像和聲音是連續的數字，沒有現成的「字」。RQ 替它們造字：像找零錢一樣，先用最大的面額付掉大部分，剩下的再用小一點的面額補，幾個硬幣就能湊出很接近的金額。每個影像位置最後變成幾個編號，可以像文字一樣讀。",
    uses: ["LongCat-2.5：每個影像位置 8 級，每級 16384 個 code。"],
  },
  "clip-siglip": {
    plain: "要讓模型看懂圖片，需要一個能把圖片轉成「有意義的向量」的 encoder。人工標註太貴，但網路上有幾十億張附帶說明文字的圖片。CLIP 讓圖片和它的說明在向量空間裡靠近、和其他說明遠離，就學會了圖片的語意；之後 VLM 直接拿這個 encoder 當眼睛。",
    uses: ["LLaVA 的 CLIP ViT-L、Gemma 3 / PaliGemma 的 SigLIP", "影像搜尋、零樣本影像分類"],
  },
  "dynamic-res": {
    plain: "把每張圖都縮成固定大小的正方形，長條的網頁截圖會被壓扁，小字的文件會糊掉。動態解析度依照圖片原本的大小和比例決定切成多少塊，大圖切多一點、小圖切少一點，細節得以保留。代價是大圖會變成很多 token，算起來比較貴。",
    uses: ["Qwen2-VL / Qwen2.5-VL / Qwen3-VL 的原生解析度", "LLaVA-NeXT、InternVL 的 AnyRes 切塊", "影片理解時按秒取樣影格"],
  },
  resampler: {
    plain: "一張高解析度的圖可能有上千個 patch，全部送進語言模型很貴，而且數量還隨圖片大小變化。Resampler 準備固定幾個「提問者」，讓它們去整張圖裡各自找需要的資訊，最後只交出這幾個人的摘要，不管圖多大，語言模型看到的 token 數都一樣。",
    uses: ["BLIP-2、InstructBLIP 的 Q-Former", "Flamingo、Idefics 的 Perceiver Resampler", "MiniCPM-V 的 resampler"],
  },
  "pixel-shuffle": {
    plain: "影像 encoder 產生的 patch 太多，語言模型處理不了那麼多 token。最直接的辦法是把相鄰的幾個 patch 合成一個：2×2 個 patch 的向量接在一起，數量變成 1/4，每個向量變寬 4 倍，資訊沒有丟掉，只是換個方式排列，之後再由一個小網路壓縮。",
    uses: ["InternVL、Idefics3、SmolVLM、Llama 4 的 pixel shuffle", "Qwen2-VL 系列的 2×2 patch merger"],
  },
  "early-fusion": {
    plain: "常見的多模態模型是先分別訓練好一個語言模型和一個影像模型，再用轉接器接起來，像兩個專家透過翻譯溝通。Early fusion 從一開始就讓同一個模型同時讀文字和圖片，兩種資訊在每一層都深入交流，理解更整合，但需要大量圖文交錯的資料從頭訓練。",
    uses: ["Meta 的 Chameleon（圖片也變成離散 token）", "Llama 4 的原生多模態預訓練"],
  },
  "audio-encoder": {
    plain: "聲音每秒有上萬個取樣點，直接送進語言模型太長，也看不出語意。Audio encoder 先把聲音轉成一張「時間 × 頻率」的頻譜圖，像樂譜一樣顯示每個時刻有哪些音高，再用 Transformer 把它壓縮成每秒幾十個向量，語言模型就能像讀圖片一樣讀聲音。",
    uses: ["OpenAI Whisper 的 encoder", "Qwen2-Audio、Qwen2.5-Omni / Qwen3-Omni、Voxtral 的音訊輸入"],
  },
  nvfp4: {
    plain: "4-bit 浮點數只有 16 個可表示的值，必須搭配 scale 才能涵蓋實際的數值範圍。scale 越精細、每組越小，誤差越小。NVFP4 讓每 16 個數字共用一個有小數的 FP8 scale，比 MXFP4 每 32 個共用一個只能是 2 的次方的 scale 更貼合數值，新 GPU 還能直接用它做矩陣乘法。",
    uses: ["NVIDIA Blackwell（B200、GB200、RTX 50 系列）的 FP4 tensor core", "TensorRT-LLM、vLLM 的 NVFP4 checkpoint（NVIDIA ModelOpt 產生）"],
  },
  qat: {
    plain: "訓練好再量化，就像衣服做好才改尺寸，總會有不合身的地方。QAT 在訓練時就讓模型「穿著量化後的衣服」練習：前向計算用的是量化後的權重，模型自己學會在這種限制下仍然表現良好，量化後幾乎看不出品質差異。",
    uses: ["Gemma 3 的 QAT 版本（INT4）", "gpt-oss 的 MXFP4、Kimi K2 Thinking 的 INT4 權重", "Muse Glimmer 1.5 的 INT4 和 NVFP4 版本"],
  },
  "qk-clip": {
    plain: "大規模訓練時，某些 attention head 的分數可能越來越大，最後 softmax 只剩一個位置有機率，訓練突然崩潰，浪費掉大量的計算。QK-Clip 像一個安全閥：每一步檢查每個 head 的最大分數，超過門檻就把這個 head 的 query、key 權重縮小一點，問題 head 被修正，其他 head 不受影響。",
    uses: ["Kimi K2 的 MuonClip optimizer（Muon + QK-Clip），15.5T token 預訓練沒有 loss 尖峰"],
  },
  "aux-free-balance": {
    plain: "MoE 的 router 很容易一直把工作交給少數幾個 expert，其他 expert 閒著學不到東西。過去的做法是加一個懲罰項，但懲罰也會干擾模型學習主要的任務。新的做法像調整排隊的優先順序：太忙的 expert 被選中的門檻提高一點、太閒的降低一點，不必加任何懲罰。",
    uses: ["DeepSeek-V3 / R1、Kimi K2、GLM-4.5 等 MoE 模型（checkpoint 裡的 e_score_correction_bias）"],
  },
  "kv-offload": {
    plain: "GPU 記憶體很貴也很小，存不了多少 KV cache，算過的開頭很快就被擠掉，下次又得重算。KV offloading 把暫時用不到的 KV cache 搬到便宜很多的 CPU 記憶體甚至硬碟，就像把不常用的書收到書庫，需要時再拿回來，總比重新寫一遍快。",
    uses: ["vLLM 的 KV offloading、LMCache", "Kimi 的 Mooncake、NVIDIA Dynamo 的 KV block manager"],
  },
  fp32: {
    plain: "每個數字用 32 個位元存，非常精確，但一個參數就要 4 bytes。70 億個參數的模型光是權重就要 28 GB。就像每筆帳都記到小數點後七位，大部分時候用不到這麼細。",
    uses: ["混合精度訓練中 optimizer 保存的主權重", "矩陣乘法和 softmax 的累加"],
  },
  bf16: {
    plain: "模型的權重大多是很小的數字，不需要記到七位小數，但偶爾會有很大或很小的值。BF16 只保留兩三位有效數字，卻保有和 FP32 一樣大的範圍，記憶體減半，訓練也不容易出錯。",
    uses: ["大多數 Hugging Face 模型發布時的精度（torch_dtype: bfloat16）", "A100、H100 上的訓練和推論"],
  },
  fp16: {
    plain: "FP16 和 BF16 一樣佔 2 bytes，但把位元多分給了精度、少分給範圍。數字一大就爆掉、一小就變成 0，訓練時得小心處理，就像一把刻度很細但很短的尺。",
    uses: ["V100、T4 等不支援 BF16 的 GPU", "較早期以 FP16 發布的模型"],
  },
  "int-dtype": {
    plain: "把每個權重四捨五入到少數幾個等距的刻度，再記下一個比例尺。刻度越少越省空間，但誤差越大。INT4 只有 16 個刻度，模型卻能縮小到原本的四分之一左右。",
    uses: ["GPTQ、AWQ 的 4-bit 權重", "LLM.int8()、SmoothQuant 的 8-bit 推論"],
  },
  fp4: {
    plain: "同樣只有 16 種可能的值，FP4 把值集中在 0 附近，越大的地方越稀疏，比較符合權重「大多很小、少數很大」的分布。再搭配每組一個比例尺，就能用 4 bit 存權重。",
    uses: ["gpt-oss 的 MXFP4 權重", "Blackwell GPU 上的 NVFP4 推論"],
  },
  safetensors: {
    plain: "下載別人的模型時，最怕檔案裡藏著會自動執行的程式。safetensors 只存數字和一張目錄，打開時只是讀資料，也能只讀需要的那一部分，又安全又快。",
    uses: ["Hugging Face 上大多數模型的權重檔", "這個網站讀取權重形狀的來源"],
  },
  "pytorch-pickle": {
    plain: "PyTorch 最早的存檔方式是把整個 Python 物件「冷凍」起來，打開時再照著指令解凍。問題是這些指令可以做任何事，打開一個來路不明的模型檔，等於執行了別人的程式。",
    uses: ["舊的 pytorch_model.bin", "訓練中途存的 checkpoint（.pt、.pth）"],
  },
  "gguf-format": {
    plain: "在自己的電腦上跑模型時，最方便的是只要一個檔案就能用。GGUF 把模型的設定、詞表和量化好的權重全部打包在一起，下載一個檔案就能直接執行。",
    uses: ["llama.cpp、Ollama、LM Studio", "Hugging Face 上的 GGUF 量化版本"],
  },
  onnx: {
    plain: "訓練好的模型通常離不開原本的 Python 程式碼。ONNX 把模型的計算步驟和權重一起存下來，就像附上完整食譜的料理包，不同的廚房（執行環境）照著做都能得到一樣的結果。",
    uses: ["ONNX Runtime、Windows 的 DirectML", "瀏覽器和手機上的模型推論"],
  },
  "trt-engine": {
    plain: "同一個模型在不同 GPU 上，最快的算法不一樣。TensorRT 會先在你的 GPU 上試過各種做法，把最快的組合存起來，之後直接照著跑。代價是換一張不同的 GPU 就得重新試一次。",
    uses: ["TensorRT-LLM 的線上服務", "NVIDIA Triton Inference Server"],
  },
  layernorm: {
    plain: "每一層算出來的數字大小可能差很多，一路傳下去會越來越大或越來越小。LayerNorm 把每個 token 的數字重新整理成平均 0、大小一致，就像每次交稿前先統一格式，下一層才好處理。",
    uses: ["GPT-2、BERT、Falcon、Phi-2", "很多影像 encoder（ViT、CLIP）"],
  },
  dyt: {
    plain: "normalization 要先看過一整個向量才能算出平均和大小，比較麻煩。研究者發現它的效果很像把太大的數字壓扁，於是直接用一條 S 形曲線逐個處理，省掉統計的步驟。",
    uses: ["Transformers without Normalization（2025）的研究模型"],
  },
  greedy: {
    plain: "模型每一步都會算出所有候選字的機率，最簡單的挑法就是每次都選最可能的那個字。這樣結果穩定、同樣的問題一定得到同樣的答案，但就像每次都點同一道菜，寫長文時容易一直重複同一句話，也不一定得到整體最好的句子。",
    uses: ["temperature = 0 的 API 呼叫", "分類、抽取、程式碼生成"],
  },
  temperature: {
    plain: "模型對每個候選字都有一個分數。temperature 決定要多相信最高分的字：調低時幾乎只選第一名，回答穩定；調高時其他候選也有機會，回答更有變化，但也更容易出錯。",
    uses: ["幾乎所有聊天和 API 的取樣設定", "推理模型通常建議 0.6 左右"],
  },
  "top-k": {
    plain: "照機率隨機挑字時，十幾萬個候選裡總有一些完全不合理的字，偶爾就會被抽中。top-k 像抽籤前先只留前 k 名，把排在後面的全部拿掉，避免抽到離譜的字。缺點是名額固定：模型很有把握時，前 k 名裡也可能混進不合理的字。",
    uses: ["Hugging Face generate 預設 k = 50", "Qwen、Gemma 建議設定裡常見 top-k = 20–64"],
  },
  "top-p": {
    plain: "top-k 不管模型有沒有把握都留固定的名額。top-p 改成從最可能的開始往下加，加到總機率夠高（例如 90%）就停：模型很有把握時，可能一兩個就夠了；不確定時，就多留一些。候選數量會自己跟著情況調整，所以是最常見的設定。",
    uses: ["OpenAI、Anthropic 等 API 的 top_p 參數", "多數開源模型建議的取樣設定"],
  },
  "min-p": {
    plain: "把 temperature 調高想讓回答更有變化時，top-p 會放進很多不通順的字。min-p 以第一名為基準，只留下機率不比第一名差太多的候選，例如至少要有第一名的十分之一。第一名很突出時只剩少數選擇，大家差不多時就保留很多選擇。",
    uses: ["llama.cpp、vLLM、SGLang 的 min_p 參數", "創意寫作常搭配較高的 temperature"],
  },
  "rep-penalty": {
    plain: "模型有時會陷進迴圈，一直重複同一個詞或同一句話。重複懲罰像寫作文時提醒自己「這個詞剛才用過了」：把前文已經出現過的字分數調低，模型就比較會換個說法。懲罰太重也有副作用，人名、程式碼的變數名稱本來就該重複。",
    uses: ["OpenAI API 的 presence_penalty、frequency_penalty", "Hugging Face 的 repetition_penalty"],
  },
  "typical-p": {
    plain: "人寫文章時，很少每個字都用最理所當然的那個，也很少用完全意想不到的字，大多落在「有點意外但合理」的範圍。如果每次都挑最可能的字，文章會很平淡、一直重複。typical sampling 照這個觀察挑字：只留下意外程度接近這一步平均值的候選，太理所當然的和太離譜的都拿掉。",
    uses: ["Hugging Face generate 的 typical_p 參數", "llama.cpp、text-generation-webui 的 typical_p"],
  },
  "top-n-sigma": {
    plain: "想讓回答多一點變化時會把 temperature 調高，但調高之後，原本機率很低的大量雜訊候選也一起被放大，top-p 一不小心就放進一堆怪字。top-nσ 觀察到真正合理的候選分數會明顯高出一截，於是用「比第一名低幾個標準差」當門檻，像考試只錄取和榜首差距不大的人，不管分數怎麼等比例調整，錄取名單都一樣。",
    uses: ["llama.cpp 的 top-n-sigma", "推理模型在較高 temperature 下取樣"],
  },
  xtc: {
    plain: "寫小說時，模型最愛用的往往是最老套的說法，例如「她的眼神閃過一絲……」。其他方法都在剔除機率低的怪字，XTC 反過來，偶爾把幾個最熱門的選擇拿掉，只留下其中最不熱門的一個，就像請作者別用第一個想到的詞，換個也合理但沒那麼常見的寫法。",
    uses: ["text-generation-webui、llama.cpp、KoboldCpp 的 xtc_threshold、xtc_probability", "小說、角色扮演等創作"],
  },
  dry: {
    plain: "長對話裡模型有時會整段打轉，每隔幾句就重複同樣的句子。一般的重複懲罰只看單字出現過沒有，連「的」和人名都一起被壓低。DRY 改成看片段：只有當下一個字會讓前文某一段重複再延長時才扣分，而且重複越長扣得越重，像只在你要背出整段一樣的台詞時才提醒你。",
    uses: ["llama.cpp、text-generation-webui、KoboldCpp 的 dry_multiplier", "長篇角色扮演、小說"],
  },
  mirostat: {
    plain: "用固定的 top-k 或 top-p 寫長文，常會出現兩種極端：越寫越保守，最後一直重複；或越寫越放開，最後語無倫次。Mirostat 像定速巡航，先設定想要的「驚奇程度」，每寫一個字就檢查剛才那個字有多意外，太意外就收緊、太平淡就放寬，讓整篇文章的風格維持穩定。",
    uses: ["llama.cpp、Ollama 的 mirostat、mirostat_tau、mirostat_eta", "長篇寫作"],
  },
  "constrained-decoding": {
    plain: "要讓程式讀模型的輸出（例如呼叫工具、填表格），格式一定要正確：少一個括號，程式就讀不了。只在 prompt 裡拜託模型「請輸出 JSON」，偶爾還是會出錯。constrained decoding 像只能選格子的答案卡：每一步先查格式規則，把不合規則的字全部遮掉，模型只能從合法的字裡挑，輸出就一定符合格式。",
    uses: ["OpenAI、Anthropic 等 API 的 structured outputs、JSON mode", "vLLM、SGLang（XGrammar）、llama.cpp（GBNF 文法）、Outlines"],
  },
  "beam-search": {
    plain: "每一步只選眼前最好的字，不一定能得到最好的整句話。beam search 同時保留幾種最有希望的寫法，一路比較到最後，再挑整句機率最高的。",
    uses: ["機器翻譯、語音辨識", "T5、BART 等摘要模型"],
  },
  "moe-router": {
    plain: "router 像是分診台，替每個 token 決定要掛哪幾科。打分方式不同，結果就不同：softmax 是各科搶同一份名額，sigmoid 則讓每一科各自評估適不適合。",
    uses: ["Mixtral、Qwen3：softmax", "DeepSeek V3、Kimi K2、GLM-5、MiniMax M2：sigmoid", "DeepSeek V4：√softplus"],
  },
  "group-routing": {
    plain: "expert 分散在很多台機器上，如果一個 token 要找的 expert 剛好分散在八台機器，就要傳八次。分組路由先挑出最相關的幾台機器，只在這些機器裡找 expert，減少來回傳送。",
    uses: ["DeepSeek V2、V3（8 組選 4 組）"],
  },
  "shared-expert": {
    plain: "每個專科醫師都得懂一些基本常識。與其讓每位都重複學，不如請一位全科醫師看所有病人，專科醫師就能更專心在自己的領域。shared expert 就是那位全科醫師。",
    uses: ["DeepSeek V2、V3、Kimi K2、GLM-4.5、Llama 4", "Qwen2-MoE、Qwen3-Next、Qwen3.5（加上 gate）"],
  },
  "fine-grained-moe": {
    plain: "八位全能的大專家，不如兩百多位各有專長的小專家：每次多找幾位一起處理，總工作量差不多，但能組合出的團隊多很多，分工也更細。",
    uses: ["DeepSeek V3（256 選 8）、Qwen3（128 選 8）", "Kimi K2（384 選 8）、Kimi K3.1 Pro（896 選 16）"],
  },
  "moe-layout": {
    plain: "模型最前面幾層處理的是很基礎的東西，每個 token 都差不多，分給不同 expert 意義不大，路由也不穩定。所以有些模型前幾層用一般的 FFN，後面才用 MoE。",
    uses: ["DeepSeek V3、GLM-4.5：前 3 層 dense", "Llama 4 Maverick：MoE 和 dense 交錯"],
  },
  "situ": {
    plain: "模型訓練到一半，有時會有少數幾個數字突然變得非常大，後面的計算跟著失準，用低精度的數字格式時特別容易出問題。SwiGLU 把兩個數字相乘，會讓這種情況更嚴重。SiTU 像是在音響上加一個限幅器：平常的音量完全不變，聲音太大時才柔和地壓在上限以下。",
    uses: ["Kimi K3", "ERNIE 5.5 Flash", "Youtu-VL-A4B"],
  },
  "multi-router": {
    plain: "MoE 像一間有很多專科醫師的醫院，router 是掛號櫃台。櫃台只有一個人時，他的判斷有盲點，常把病人分給不是最合適的醫師。Multi-Router 請好幾個人各自評分，再把分數加起來決定，看診的醫師人數不變，但分配得更準。",
    uses: ["ERNIE 5.5 Flash：兩個 router 一起替 latent MoE 的 expert 打分數。"],
  },
  "identity-expert": {
    plain: "句子裡的「的」「了」很好猜，專有名詞和數字就難得多，但一般的 MoE 對每個 token 都花一樣多的計算。Identity expert 像是考卷上的「跳過」選項：遇到簡單的 token，router 可以把幾個名額給它，直接把輸入傳下去，省下的計算留給難的 token。",
    uses: ["LongCat-2.5：768 個 expert 之外有 128 個 identity expert，每個 token 從 896 個選項選 12 個。"],
  },
  "latent-moe": {
    plain: "每個 expert 都處理完整大小的向量，很佔空間也很佔傳輸頻寬。Latent MoE 先把向量壓小，讓 expert 在小空間裡工作，同樣的預算就能請更多 expert。",
    uses: ["NVIDIA Nemotron 3 Super（512 選 22）"],
  },
  "aux-loss": {
    plain: "如果 router 老是把工作丟給同幾個 expert，那幾個會忙不過來，其他的閒著也學不到東西。aux loss 在分配不平均時給模型扣分，逼它把工作分散。",
    uses: ["Switch Transformer、Mixtral、gpt-oss", "Qwen3（global-batch 版本）"],
  },
  "kv-eviction": {
    plain: "對話越長，KV cache 就越大，最後會塞爆 GPU 記憶體。但人讀一本書時，也不會記住每一個字，只會記住重點和剛讀到的那幾頁。KV cache eviction 就是替 KV cache 設上限，滿了就依某個規則丟掉看起來最不重要的 token。各種方法的差別，在於怎麼判斷哪些 token 重要。",
    uses: ["NVIDIA kvpress 收錄了 StreamingLLM、SnapKV、PyramidKV、TOVA 等方法，可以直接套在 Hugging Face 模型上", "長文摘要、超長對話這類記憶體非常有限的部署和研究"],
  },
  "streaming-llm": {
    plain: "讓模型一直聊下去，KV cache 就會無限變大。最直覺的辦法是只記住最近的內容，但真的這樣做，模型很快就開始胡言亂語。原因是模型習慣把多餘的注意力放在最前面幾個 token 上，像開會時不知道看哪裡就看主席。StreamingLLM 永遠留著開頭這幾個 token，再加上最近的一段，就能穩定地一直生成下去。",
    uses: ["聊天機器人、即時字幕這類不會結束的串流生成", "Hugging Face Transformers 曾內建 SinkCache；kvpress 的 StreamingLLMPress"],
  },
  h2o: {
    plain: "一場會議裡，不是每句話都一樣重要，大家反覆提到的那幾句才是重點。H2O 發現 attention 也是這樣：少數 token 一直被注意。所以它替每個 token 記一個「被注意過多少」的總分，KV cache 滿了就丟總分最低的，同時保留最近幾個還來不及累積分數的 token。",
    uses: ["H2O、Scissorhands、TOVA 等研究；kvpress 的 TOVAPress", "啟發了後來依 attention 分數挑 token 的方法"],
  },
  snapkv: {
    plain: "請 AI 讀一份很長的報告再回答問題時，報告佔了 KV cache 的絕大部分，但回答時只會用到其中幾段。SnapKV 先讀完報告和問題，看問題最注意報告的哪些地方，只把這些段落留下來，其他的丟掉，就像考試前依照題目在課本上畫重點，只帶重點進考場。",
    uses: ["長文問答、文件摘要等 prompt 遠比回答長的工作", "kvpress 的 SnapKVPress；PyramidKV、Ada-KV 等後續方法的基礎"],
  },
  pyramidkv: {
    plain: "如果每一層都只能留一樣多的 token，有的層會不夠，有的層會浪費。研究發現模型靠近輸入的層看得很廣，越往上越只盯著少數重點，就像先瀏覽全文、再聚焦在幾個關鍵字。PyramidKV 讓下面的層多留一點、上面的層少留一點，同樣的總記憶體下，留下來的資訊更有用。",
    uses: ["PyramidKV、Ada-KV 等研究；kvpress 的 PyramidKVPress、AdaKVPress", "KV 預算非常緊的長文推論"],
  },
  quest: {
    plain: "直接丟掉 KV cache 很冒險：現在看似不重要的內容，下一個問題可能正好用到。Quest 什麼都不丟，而是每一步只翻閱最相關的幾頁，就像在圖書館查資料，不必把整座書庫搬到桌上，只要先看目錄，挑出最可能相關的幾本書。記憶體沒有省，但每一步要讀的資料少很多。",
    uses: ["長文 decode 的加速（被記憶體頻寬卡住時）", "和 DSA、NSA 等訓練進模型的稀疏 attention 是同一類想法"],
  },
  "prefix-cache-eviction": {
    plain: "Prefix caching 把算過的開頭存起來重用，但 GPU 記憶體有限，新的請求進來時總得清掉一些舊的。該清掉誰？就像冰箱滿了，通常先丟最久沒動過的東西。快取淘汰策略決定先丟哪一段 KV cache，讓常用的 system prompt 和正在進行的對話留下來，只出現一次的 prompt 先離開。",
    uses: ["vLLM 的 automatic prefix caching（依最後使用時間的 LRU）", "SGLang 的 RadixAttention（前綴樹從樹葉開始 LRU 淘汰）"],
  },
  "kv-preemption": {
    plain: "推論引擎同時跑很多請求，但沒有人知道每個回答會寫多長。寫到一半 KV cache 不夠了，就得先請某些請求暫停，把位置讓出來。被暫停的請求的 KV cache 可以先搬到 CPU 記憶體寄放（swap），也可以乾脆丟掉、之後再重新算一次（recompute），就像餐廳客滿時，請客人先到外面等，或晚點重新點餐。",
    uses: ["vLLM、SGLang、TensorRT-LLM 的排程器", "vLLM 的 preemption mode（V1 只用 recompute）"],
  },
  "kv-tier-policy": {
    plain: "把 KV cache 放到 CPU 記憶體和 SSD 可以存更多，但搬資料要時間，什麼時候搬下去、什麼時候搬回來，會大大影響速度。這就像書桌、書櫃和倉庫：有人一買新書就順手在書櫃放一本備份（write-through），有人等書桌堆不下了才收（write-back）；知道明天要用哪本，今晚就先拿出來（prefetch）。",
    uses: ["SGLang HiCache（write_through、write_back、write_through_selective）", "NVIDIA Dynamo 的 KV block manager、LMCache、Mooncake Store"],
  },
  "cache-aware-routing": {
    plain: "大型服務會同時開很多台推論伺服器，每台只記得自己算過的 KV cache。如果請求隨便分配，第二輪對話被送到另一台，前一輪存下的 KV cache 就用不上了。Cache-aware routing 像熟客回到同一位服務生那裡，對方記得之前聊過什麼，不用從頭解釋；但那位服務生太忙時，還是會改由別人接手。",
    uses: ["SGLang 的 router（sgl-router）的 cache-aware 負載平衡", "llm-d、NVIDIA Dynamo 的 KV-aware router、vLLM production stack"],
  },
  "kv-merging": {
    plain: "KV cache 放不下時，直接刪掉一些 token，等於把那幾頁筆記撕掉，之後要查就沒了。但很多筆記其實在講同一件事。KV 合併像是整理筆記時，把五條幾乎一樣的重點濃縮成一條：頁數變少，大意還在，只是失去個別的細節。",
    uses: ["長文問答和摘要，預算緊、又不想完全丟掉內容時", "D2O、KVMerger、LOOK-M（圖文 prompt）；DMC 是訓練版"],
  },
  "kv-layer-merge": {
    plain: "模型有幾十層，每一層都替每個 token 存一份自己的 K、V，但相鄰兩層的內容往往大同小異。這像是一份文件每改一個字就另存新檔，資料夾裡全是幾乎相同的版本。跨層壓縮改成只存一份共用的底稿，再記下每一層改了哪裡，需要時還原。",
    uses: ["長文推論，可以和量化、淘汰疊加使用", "訓練時就共用的版本：Gemma 4 E2B / E4B 的 Shared KV、CLA"],
  },
  kivi: {
    plain: "量化像是用同一把尺量所有東西：只要裡面有一個特別大的，刻度就得拉寬，其他小東西全擠在同一格。KV cache 的 K 剛好有幾個通道總是特別大。KIVI 先看清楚大數字躲在哪裡，再決定怎麼分組：K 每個通道配一把尺，V 每個 token 配一把尺，大的不會拖累小的，2-bit 也能保住大部分品質。",
    uses: ["Hugging Face Transformers 的 QuantizedCache 採用 KIVI 類的做法", "後續低位元 KV 量化方法的基準"],
  },
  turboquant: {
    plain: "量化 KV cache 麻煩的是，每個向量的數字長得都不一樣，有的平均、有的集中在少數幾維，很難準備一把適合所有人的尺。TurboQuant 先把向量隨機轉一個方向，像把一碗料分布不均的湯攪勻，之後每一匙的味道都差不多。這時只要一把事先做好的尺，就能量所有向量，壓得很小又量得準。",
    uses: ["KV cache 量化，也用在向量搜尋的索引壓縮", "隨機旋轉的想法和 QuaRot、Hadamard rotation 相同"],
  },
  "kv-mixed-quant": {
    plain: "行李箱空間有限時，不會每件衣服都帶，也不會全部壓成一樣扁：正式服裝要好好掛著，T 恤可以捲起來，用不到的就不帶。混合精度 KV cache 用同樣的方式整理記憶：關鍵的 token 保留清楚的版本，次要的存成模糊的版本，完全沒用的才刪掉，同樣的記憶體能留住更多有用的東西。",
    uses: ["記憶體預算很緊的長文和長推理", "研究方向：把淘汰和量化合成同一個分配問題"],
  },
  "fp4-kv": {
    plain: "把 KV cache 壓成 4-bit 可以少讀很多資料，但 GPU 如果看不懂這種格式，每次用之前都要先解壓縮，就像把文件鎖進保險箱，省了空間，卻每次都要花時間開鎖。FP4 KV cache 選的是 GPU 本來就認得的 4-bit 格式，讀進來幾乎可以直接算，省空間的同時也真的變快。",
    uses: ["Blackwell GPU 上的長文 decode", "研究：NVFP4-MLA（DeepSeek-R1、Kimi K3）、BiTonic（在 H100 上用 NVFP4 KV）"],
  },
  "kv-lowrank": {
    plain: "KV cache 的每個向量都有幾千個數字，但很多數字會一起變動，知道其中一部分就能推出其他的。這像記錄一個人的身材，不必量一百個部位，知道身高、體重和幾個關鍵尺寸，其餘大致推得出來。低秩方法找出這些關鍵尺寸，只存它們，用到時再推回完整的向量。",
    uses: ["沒有用 MLA 訓練、又想縮小 KV cache 的現成模型", "可以和量化疊加（Palu 的論文就這樣做）"],
  },
  "future-kv": {
    plain: "決定哪些筆記可以丟，只看「剛才翻過哪幾頁」並不可靠，因為接下來的問題可能完全不同。這類方法先猜之後會怎麼用：有的先打幾份草稿，看會翻到哪幾頁；有的依照過去提問的規律算機率；有的乾脆要求只看筆記就能把原文講回來。留下來的內容比較符合真正回答時的需要。",
    uses: ["長文問答、多輪對話、同一份文件被問很多次", "NVIDIA kvpress 收錄 Expected Attention 等方法"],
  },
  rkv: {
    plain: "推理模型思考時很愛自言自語：「等一下，再檢查一次」，同樣的結論可能寫五遍。如果只挑看起來重要的句子留下，五遍都會被留下來，筆記本就滿了。R-KV 像整理會議紀錄的人，除了問「這句重要嗎」，還問「這句前面是不是已經記過」，重複的只留一次，空間留給不同的線索。",
    uses: ["推理模型的長思考、RL 訓練時大量取樣", "同方向的 2026 年研究：BreadthKV（低精度多留一點）"],
  },
  dms: {
    plain: "用固定規則刪記憶，就像請陌生人幫忙整理書桌，他不知道哪些文件你還要用。DMS 花一點時間訓練，讓模型學會自己整理：看完一份文件就標記「可以丟了」，但先在桌邊放一會兒，確定重點已經抄進筆記才真的丟掉。這樣可以丟得更多，又不太影響答案。",
    uses: ["推理模型的長思考、同時取樣很多答案", "NVIDIA 的研究，公開過 Qwen3 的 DMS 版本"],
  },
  "kv-retrieval": {
    plain: "書桌（GPU）太小，放不下整套百科全書，但把不常看的冊數丟掉又怕之後要查。KV 檢索把整套書放在隔壁房間（CPU 記憶體），桌上只留一本索引。每次有問題就先查索引，只把相關的幾頁拿過來看，書都還在，桌面也不會爆滿。真正的困難是跑到隔壁房間要時間，所以有的方法會先猜下一頁要什麼、提早去拿。",
    uses: ["單卡跑超長 context", "InfLLM、RetrievalAttention、ShadowKV、SpeCache"],
  },
  "pic-cache": {
    plain: "Prefix caching 像是只認得「開頭一模一樣」的考卷，前面多一個字，後面算過的全部作廢。但查資料回答問題時，常常是同樣幾份文件換個順序出現。非前綴重用把每份文件當成可以搬動的積木：各自先算好、存起來，用的時候拼在一起，只修補接縫附近受影響的部分，不必整份重讀。",
    uses: ["RAG、多份文件問答、few-shot 範例順序會變的 prompt", "LMCache 內建 CacheBlend"],
  },
  cachegen: {
    plain: "把算好的 KV cache 存在別台機器，下次就不用重算，但它的體積可能是原文的幾萬倍，搬過來反而更慢。這跟線上看影片的問題一樣：原始畫面太大，沒辦法直接傳。CacheGen 借用影片壓縮的想法，只記錄相鄰內容的差異，網路順時傳清楚的版本，塞車時自動降低畫質，讓模型盡快開始回答。",
    uses: ["從遠端儲存或別的機房載入 KV cache", "LMCache 內建 CacheGen 編碼"],
  },
  "lossless-kv": {
    plain: "量化 KV cache 省得多，但服務上線的人常常不放心：萬一某個長文任務剛好因此答錯怎麼辦？無損壓縮像把檔案壓成 zip，解開後一個字都不差，所以完全不用重新評估模型的品質。代價是省得比較少，大約三成，因為數字的後半段近乎隨機，沒有規律可以壓縮。",
    uses: ["對輸出品質要求嚴格、不能接受任何改變的服務", "搬到 CPU、SSD 時減少傳輸量；LoomKV、KVSeal（2026 年的研究）"],
  },
  "kv-pool": {
    plain: "每台推論伺服器各自存 KV cache，就像公司每個人都把資料存在自己的電腦：同一份文件被十個人各自下載、各自整理一遍。KV 池像共用的雲端硬碟，任何人整理過的內容都放進去，其他人直接拿來用。這樣請求也不必一定送回原本那台機器，負載比較容易平均。",
    uses: ["Mooncake（Kimi）、LMCache、NVIDIA Dynamo", "CXL 共享記憶體的研究：Beluga、TraCT"],
  },
  "layerwise-kv": {
    plain: "從硬碟載入很大的 KV cache 時，如果等全部載完才開始計算，GPU 只能乾等。但模型是一層一層算的，一開始只需要第一層的資料。這就像看線上影片不必整部下載完，先載好開頭就能播放，後面邊看邊載。逐層載入讓傳輸和計算同時進行，等待的時間幾乎消失。",
    uses: ["LMCache、Mooncake 等的 layer-wise 傳輸", "多輪對話讀回歷史、PD 分離時傳送 KV"],
  },
  "kv-restore": {
    plain: "對話停了一陣子，KV cache 已經被清掉，現在要接回來。整份從硬碟讀很慢，整份重算也很慢，但兩件事用的是不同的資源，一個用頻寬、一個用 GPU。這像兩個人從隧道兩端同時往中間挖，比單獨一個人挖到底快。HCache 換了另一個角度：只存半成品，拿回來加工一下就能用，比存成品更省空間。",
    uses: ["多輪對話和 RAG 的 KV 還原", "GQA、MLA 模型的 KV 本來就小，HCache 的優勢會變少"],
  },
  "kv-ttl": {
    plain: "Agent 做事時常常停下來等工具：查網頁、跑程式、讀檔案。這時模型沒在算，看起來像已經離開的客人，座位很容易被收走；幾秒後他帶著結果回來，卻發現得重新排隊點餐。這類方法在桌上放一張「馬上回來」的牌子，寫明保留多久：很快回來的就留著，太久沒回來才收掉。",
    uses: ["程式 agent、會呼叫工具的多輪任務", "Continuum、TripleKV；API 的 prompt cache TTL 選項"],
  },
  cartridge: {
    plain: "同一本產品手冊每天被問幾千次，每次都把整本攤開來讀，既佔空間又慢。不如請人先花一個晚上讀熟，自己出題練習，做成一張小抄，之後回答問題只要看小抄。Cartridge 就是模型替一份文件做的小抄：製作時花一次功夫，之後每次使用都只佔很少的 KV cache。",
    uses: ["內容固定、被大量查詢的文件或程式庫", "gist token、CCM：對話歷史和指令的壓縮"],
  },
  vattention: {
    plain: "PagedAttention 把 KV cache 切成小塊到處放，省空間，但讀的人得拿著清單一塊一塊找，每一種 attention 程式都要重寫。作業系統幾十年前就解決過同樣的問題：程式以為自己有一整塊連續的記憶體，實際放在哪裡由硬體對照。vAttention 把這招用在 GPU 上，省空間的好處還在，程式照原本的寫法就能跑。",
    uses: ["想直接用新的 attention kernel、又不想改成分頁版本時", "同一張 GPU 上多個模型彈性共用記憶體"],
  },
  "kv-isolation": {
    plain: "快取讓送過的內容第二次更快，但「快」本身就是線索。像圖書館的書如果馬上就能拿到，表示剛才有人借過。多人共用 KV cache 時，別人只要送出猜測的句子、量一下回應時間，就可能知道你問過什麼。快取隔離替每個客戶的快取加上自己的鎖，只有自己人能命中，時間上的線索就消失了。",
    uses: ["多租戶的 LLM 服務、處理敏感資料的部署", "vLLM 的 cache_salt；API 供應商以組織為單位隔離 prompt cache"],
  },
  "kv-comm": {
    plain: "兩個模型合作時，通常是一個把想法寫成文字，另一個再從頭讀。這像兩個同事只能靠信件溝通：寫信要時間，讀信也要時間，沒寫進去的就漏掉了。KV cache 是模型讀完東西後腦中的狀態，如果能直接翻譯給對方，就省掉寫和讀。難的是每個模型的「腦內語言」都不同，中間需要翻譯。",
    uses: ["多 agent 協作、大模型 prefill 搭配小模型 decode", "研究階段：BridgeKV、Universal Neuralese"],
  },
  "expert-choice": {
    plain: "讓學生自由選課，熱門老師的教室會爆滿，冷門老師沒有人。與其一直勸學生分散，不如換成老師挑學生：每位老師固定收 30 人，挑最適合自己的，教室自然不會爆滿。Expert Choice 就是讓 expert 來挑 token。缺點是老師要先看到全部的報名表，但生成文字時，後面的 token 還沒報名。",
    uses: ["Google 的 encoder、視覺和擴散模型的研究", "自回歸的 LLM 幾乎都用 token 選 expert"],
  },
  "hash-routing": {
    plain: "Router 常常偏愛少數幾個 expert，要花很多工夫糾正。有沒有辦法一開始就公平？Hash Layer 像照學號分班，完全不管興趣，但每班人數一定差不多；BASE Layer 像排課系統，先問每個人的志願，再在每班人數相同的條件下，找出整體最滿意的分法。這兩種方法讓人看清楚：學習式的 router 到底帶來多少好處。",
    uses: ["研究上的重要對照組：檢驗學到的 router 有沒有真的比較好"],
  },
  "moe-capacity": {
    plain: "GPU 喜歡大小固定的工作，但每個 expert 會收到多少 token 事先不知道。早期的做法像每間教室固定擺 40 張椅子：來了 50 人，有 10 人只能離開；只來 20 人，剩下的椅子就空著浪費。後來的做法是依實際人數擺椅子，沒有人被趕走，也沒有空位，但需要特別設計的計算程式。",
    uses: ["GShard、Switch Transformer 用 capacity factor", "MegaBlocks 之後的 LLM 多半是 dropless，如 DBRX、OLMoE"],
  },
  "router-z-loss": {
    plain: "Router 替 expert 打分時，10 分比 9 分，和 1000 分比 999 分，選出來的結果一樣，所以沒有人阻止分數越打越高。但數字太大時，低精度的電腦會算不準，訓練到一半可能突然失控。z-loss 就像規定評分不能無限加碼：你可以說誰比較好，但分數要維持在合理的範圍。",
    uses: ["ST-MoE、OpenMoE 等模型的訓練", "也用在輸出 logits，減少訓練不穩定"],
  },
  "soft-moe": {
    plain: "Router 做的是非黑即白的選擇，選錯了也不知道沒選的那個會不會更好，因為它根本沒被用到。Soft MoE 不選邊，而是調配：像調酒師依客人的口味，把幾種基酒照比例混合，每一種都有參與，比例可以慢慢調整到最好。訓練因此平順許多，只是逐字生成時還看不到後面的字，用起來有限制。",
    uses: ["影像模型（Soft MoE）、多任務微調（SMEAR）", "Lory：語言模型預訓練的研究"],
  },
  "dynamic-k": {
    plain: "一般的 MoE 規定每個 token 都要找 8 位專家會診，不管是感冒還是疑難雜症。但句子裡有很多很容易的部分，例如逗號或固定片語，根本不用這麼多專家。動態路由像分級看診：簡單的看一位就好，困難的才召集更多人，整體花的時間差不多，心力用在真正需要的地方。",
    uses: ["LongCat-Flash / LongCat-2.0 的 zero-computation expert", "AdaMoE、DynMoE；推論時的 expert skipping"],
  },
  "routing-free": {
    plain: "一般的 MoE 像公司總機，每通電話都由總機判斷要轉給誰，但總機其實不太清楚每位專家會什麼。Routing-Free MoE 改成群組廣播：問題丟進群組，覺得自己幫得上忙的專家自己舉手，幫不上的保持安靜。判斷的人就是做事的人，不會有總機分錯人的問題，舉手的人數也會依問題的難度改變。",
    uses: ["2026 年的研究，目前沒有公開的大型模型採用"],
  },
  "hetero-moe": {
    plain: "如果所有工具都一樣大，修手錶和修卡車都得用同一把扳手。一般的 MoE 就是這樣，每個 expert 大小相同，不管 token 簡單或困難。異質 expert 準備了幾組不同大小的工具，先決定要用哪一箱，再從箱子裡挑合適的一把。簡單的工作用小工具，省下的力氣留給困難的部分。",
    uses: ["MoHGE：2026 年的研究，針對工業部署設計"],
  },
  "global-experts": {
    plain: "每一層都養一整隊專家，結果第 5 層和第 20 層的專家可能會一樣的東西，等於花兩份薪水。GMoE 像公司成立一個共用的專家中心，各部門需要時都去那裡找人，自己只留一位熟悉內部狀況的助理。另外還有一本工作紀錄跟著案子走，避免每個部門都把它送去問同一位專家。",
    uses: ["GMoE：2026 年的研究"],
  },
  peer: {
    plain: "把專家分得越細，組合就越靈活，但如果有一百萬位專家，光是一個一個問「你會不會」就問不完。PEER 替每位專家安排座位，像電影院的第幾排、第幾號：先問哪幾排合適、再問哪幾號合適，兩千次左右就能在一百萬人裡找到人。每位專家只懂很小的一件事，靠很多人一起合作。",
    uses: ["Google DeepMind 的研究；大型模型目前沒有直接採用"],
  },
  "moe-attention": {
    plain: "MoE 模型把 FFN 變成按需取用的專家，但 attention 還是每個字都全員出動。這像公司的技術部門改成外包，開會卻仍然每場都要全體參加。MoE attention 讓開會也分組：每個 token 只啟用幾組最合適的 attention。要注意的是會議紀錄（KV cache）最好大家共用一份，不然省了計算，卻多花記憶體。",
    uses: ["JetMoE-8B；ModuleFormer、SwitchHead 等研究"],
  },
  mod: {
    plain: "模型不管讀到多簡單的字，都會老老實實走完每一層。這像公司規定每份公文都要蓋滿 60 個章，連請假單也一樣。Mixture-of-Depths 讓每一關自己判斷：重要的文件留下來仔細看，其他直接送往下一關。每一關處理的件數是固定的，所以總工作量可以事先算好，不會突然塞車。",
    uses: ["Google DeepMind 的 MoD、Mixture-of-Recursions 等研究"],
  },
  scmoe: {
    plain: "大型 MoE 的 expert 分散在很多台機器，每一層都要把資料寄出去、等對方算完再寄回來，GPU 有很多時間在等快遞。ScMoE 的做法是提早下單：這一層需要的 expert，用上一層的結果就先送出去，等待的同時先做手邊的工作，做完時包裹也剛好寄到。等待沒有消失，只是被別的工作蓋過去了。",
    uses: ["LongCat-Flash（560B）", "其他隱藏通訊的做法：DeepSeek 的 DualPipe、shared expert 和傳輸重疊"],
  },
  "head-parallel": {
    plain: "Expert 分散在各張 GPU 時，每批包裹要寄去哪、寄多少都不一定，有的倉庫塞爆，有的閒著。Head Parallel 改變分工方式：每個包裹都拆成固定的四份，第一份永遠送一號倉庫、第二份永遠送二號倉庫。每個倉庫收到的量一定相同，路線也固定，選哪位專家變成倉庫內部的事，不影響運送。",
    uses: ["2026 年的研究，還沒有超大規模的公開模型採用"],
  },
  upcycling: {
    plain: "已經花大錢訓練好一個模型，想改成 MoE 時，難道要全部重來？Upcycling 像把一位資深員工複製成八位：一開始八個人會的完全一樣，再讓他們各自接不同的案子，慢慢變成不同領域的專家。起點比從新人開始高得多，但如果分工不夠清楚，八個人可能一直都差不多，就浪費了。",
    uses: ["Qwen1.5-MoE、Skywork-MoE 等由 dense 模型起步", "Expert Upcycling：擴充現有的 MoE"],
  },
  eplb: {
    plain: "超市有八個櫃檯，每個只處理特定商品。平常分配得很平均，但颱風前大家都來買泡麵，泡麵櫃檯大排長龍，其他櫃檯沒事做。與其要求客人改買別的，不如臨時多開兩個泡麵櫃檯。EPLB 就是這樣：觀察哪些 expert 最熱門，多放幾份在別的 GPU 上，並重新安排位置，讓每張卡差不多忙。",
    uses: ["DeepSeek-V3 / R1 的線上服務，DeepSeek 開源的 EPLB", "vLLM、SGLang 的 expert parallel 部署"],
  },
  "expert-offload": {
    plain: "幾百 GB 的 MoE 模型，一般人的顯示卡放不下，但每個字其實只用到其中一小部分。Expert offloading 像把工具分成腰帶和倉庫：最常用的掛在腰上（GPU），其他放倉庫（CPU 記憶體）。需要倉庫裡的工具時，可以請人提早拿過來，也可以乾脆把零件送進倉庫，在那裡加工完再拿回來。",
    uses: ["KTransformers、llama.cpp 在單張 GPU 加大記憶體的電腦上跑 DeepSeek 等大型 MoE", "MoE-Infinity、Fiddler；手機上的 MoE"],
  },
  "expert-pruning": {
    plain: "MoE 模型請了幾百位專家，但實際上有些人整年接不到幾個案子，有些人會的和隔壁同事一樣，薪水（記憶體）卻照付。Expert pruning 就是盤點人力：看誰常被找、出手時影響多大，把貢獻最小的裁掉，或把兩個很像的職位合併。模型變小之後，原本放不下的機器就跑得動了。",
    uses: ["Cerebras 釋出的 REAP 版模型", "只需要特定能力（例如寫程式）的部署"],
  },
  "moe-quant": {
    plain: "MoE 有幾百位專家，如果替每個人都準備同樣豪華的裝備，倉庫很快就滿了。但有些專家換成簡單的裝備也做得一樣好，有些卻會頻頻出錯。MoE 量化就是逐一試出誰需要好裝備：怕出錯的保留精細的版本，其他用粗略的版本。出場次數多的人，不一定就是最需要好裝備的人。同時要確認派工的人（router）沒有因此派錯人。",
    uses: ["DeepSeek、Kimi 等大型 MoE 的 FP4、GGUF 動態量化版本", "QMoE、GEMQ 等研究"],
  },
  "routing-replay": {
    plain: "RL 訓練像事後檢討一盤棋：先下完，再回頭分析每一步該不該這樣走。如果檢討時棋盤上的棋子位置和當時不一樣，檢討就沒有意義。MoE 很容易發生這種事，因為數字的微小誤差會讓 token 改走別的 expert。Routing replay 把當時的路線記錄下來，檢討時照著原路重走，分析的才是同一盤棋。",
    uses: ["MoE 模型的 GRPO 等 RL 訓練", "verl、slime 等 RL 框架的相關選項"],
  },
  "modular-moe": {
    plain: "幾家醫院想合作訓練模型，但病歷不能離開院內。FlexOlmo 讓每家醫院在自己的機房訓練一位專家，只把專家送出來，資料留在原地。因為大家都先受過同樣的基礎訓練，溝通方式一致，組在一起就能合作。哪天某家醫院想退出，把它的專家請走就好，不用整個模型重新訓練。",
    uses: ["Ai2 的 FlexOlmo", "資料不能共享的跨機構合作、依授權切換內容"],
  },
  "lora-moe": {
    plain: "同一個模型想同時擅長寫程式、翻譯和客服，用一個 LoRA 全部學會，常常顧此失彼。這個方法替每種任務各準備一個小外掛，再請一位調度員看輸入決定比例：這題用七成程式、三成翻譯。原本的模型完全不動，外掛又很小，加幾個也不會變慢多少。",
    uses: ["多任務微調、組合現成的 LoRA", "減少微調時忘記原有知識（LoRAMoE）"],
  },
  ffn: {
    plain: "Attention 只負責讓字和字之間交換資訊，它本身做的是加權平均，不太會「思考」拿到的內容。可以把一層想成開會加上回座位：attention 是大家在會議上交換消息，FFN 是每個人回到自己的座位，把聽到的內容整理成結論。整理的方法是先把內容攤開到更大的桌面上，挑出有用的部分，再收成原本的大小。每個字都用同一套方法，各做各的。",
    uses: ["所有 Transformer 模型的每一層", "GPT-2、BERT、T5 v1.0 用基本款；Llama、Qwen 等新模型改用有 gate 的 SwiGLU", "MoE 的每個 expert 就是一個小型的 FFN"],
  },
  "activation-fn": {
    plain: "如果網路裡只有矩陣乘法，疊一百層也等於一層，因為矩陣乘矩陣還是一個矩陣，學不會「如果……就……」這種判斷。激活函數就是加在中間的開關。ReLU 像普通的電燈開關：不夠亮就完全關掉。GELU 和 SiLU 像可以調光的旋鈕：接近關閉時是慢慢變暗，訓練時比較容易微調，所以現在的語言模型大多用這兩種。",
    uses: ["GELU：BERT、GPT-2、多數 ViT", "SiLU：Llama、Qwen、Mistral 的 SwiGLU", "ReLU：原始 Transformer、OPT"],
  },
  relu2: {
    plain: "SwiGLU 效果好，但每個 FFN 要多一個矩陣當開關。能不能不加矩陣，也得到類似的效果？ReLU² 的做法是讓每個神經元自己決定音量：訊號弱的，平方後幾乎聽不到；訊號強的，平方後更響亮；負的直接靜音。像班上舉手發言，舉得越高的人發言時間越長，沒舉手的就不用理會。",
    uses: ["NVIDIA Nemotron 3 系列", "modded-nanogpt 等小模型訓練競賽", "想利用稀疏性加速推論的研究"],
  },
  "parallel-block": {
    plain: "一般的模型每一層要做兩件事，而且第二件要等第一件做完：先交換資訊，再各自消化。如果兩件事同時做，就能省下等待的時間。就像做菜時，切菜和煮湯同時進行，比切完才開火快；缺點是這鍋湯用不到剛切好的菜，要等下一鍋。平行 block 就是讓 attention 和 FFN 一起開工，最後把兩份結果一起加回去。",
    uses: ["GPT-J、GPT-NeoX、Pythia", "PaLM、Falcon、Cohere Command R", "現在的新模型大多回到依序計算"],
  },
  "ffn-memory": {
    plain: "模型知道「法國的首都是巴黎」，這件事到底存在哪裡？一個有用的看法是把 FFN 當成一大排抽屜：每個抽屜外面貼著標籤，寫著「看到什麼情況就打開我」，裡面放著對應的知識。輸入進來時，同時和所有標籤比對，符合的抽屜打開，把裡面的東西加進這個字的筆記。放大 4 倍，就是準備更多抽屜。",
    uses: ["解釋模型怎麼記住事實（可解釋性研究）", "模型編輯：直接改權重來更新某個事實", "Memory Layer、Engram 等設計的想法來源"],
  },
  "memory-layer": {
    plain: "想讓模型記住更多知識，最直接的方法是加大 FFN，但每個字都要走過全部的參數，越大越慢。這就像為了查一個詞，把整本百科全書從頭讀到尾。Memory layer 改成有索引的百科全書：內容可以非常厚，但每次只翻到最相關的幾頁。知識量增加很多，每次查詢花的時間幾乎不變。",
    uses: ["Meta 的研究：在 80 億參數以下的模型加上最多 1280 億參數的記憶", "類似想法：DeepSeek 的 Engram、PEER"],
  },
  kan: {
    plain: "一般的神經網路，每條連線只有一個數字，代表「放大幾倍」，彎曲的部分全靠固定的激活函數，要疊很多神經元才能湊出複雜的曲線。KAN 換個方向：讓每條連線自己學一條曲線。像用樂高拼一個圓弧，MLP 用很多直的積木慢慢湊，KAN 則是訂做幾塊彎的積木，數量少很多，也看得出每塊的形狀。",
    uses: ["擬合物理公式、解偏微分方程等科學計算", "需要看懂模型學到什麼的小型問題", "目前沒有主流的 LLM 採用"],
  },
  "hyper-conn": {
    plain: "所有層共用一條 residual stream，就像全公司只有一塊白板：每個人都往上面加東西，前面寫的很快就被淹沒，而且不管內容重不重要，都用同樣大的字寫。Hyper-Connections 準備好幾塊白板，每個人可以決定要看哪幾塊、把結果寫多大到哪一塊，也會定期把幾塊的內容互相抄寫。重要的資訊就能留得比較久。",
    uses: ["ByteDance 提出，在 dense 和 MoE 的語言模型上驗證", "NemoChonk 的 Wide Residual（3 條 stream）是類似的做法", "後續的改良：DeepSeek 的 mHC、Qwen 的 Gated Residual"],
  },
  attnres: {
    plain: "接力寫報告時，每個人都在同一份稿子後面一直加，到第一百個人時，稿子又長又亂，想找第三個人寫的重點非常困難。Attention Residuals 讓每個人的稿子分開保存，輪到自己時，先看一遍各份的標題，決定哪幾份和現在的工作最有關，再依比重參考。份數太多時，就每十幾個人先合成一份章節摘要，只看各章的摘要。",
    uses: ["Kimi K3、K3.1（每 12 層一個區塊）", "論文先在 Kimi Linear 48B 的架構上重新訓練驗證；公開的 Kimi Linear 權重仍是一般的 residual"],
  },
  denseformer: {
    plain: "一般模型的每一層只看得到上一層交出來的稿子，很早以前的內容已經改過太多次，找不回原樣。DenseFormer 讓每一層都能翻到之前每一版的稿子，並替每一版設定固定的參考比重，例如「上一版 70%、第一版 20%、第五版 10%」。這些比重只是幾千個數字，幾乎不增加模型大小，卻讓早期的資訊能直接傳到後面。",
    uses: ["研究，後續跨層連接（例如 Attention Residuals）的前身"],
  },
  "value-residual": {
    plain: "傳話遊戲玩到第三十個人，原本的句子常常已經走樣。模型的層數一多，也會有同樣的情況：深層的字已經混進太多別人的資訊，快要認不出自己是誰。Value residual 的做法是把第一個人聽到的原句印出來，後面每個人傳話時都能對照原句，再加上自己的理解。這條捷徑幾乎不用增加參數。",
    uses: ["ResFormer / SVFormer 論文", "modded-nanogpt 等小模型訓練競賽常用的技巧"],
  },
  "residual-scaling": {
    plain: "剛開始訓練時，每一層都還不會做事，輸出接近亂數。幾十層的亂數全部加進主幹，原本的資訊就被蓋住，模型很難開始學。這就像一個新成立的樂團，每個人都用最大音量亂彈，什麼都聽不清楚。Residual scaling 先把每個人的音量調到接近零，讓主旋律清楚，等每個人練好了，再把自己的音量慢慢調大。",
    uses: ["LayerScale：DINOv2 等深層的 ViT", "固定倍率：IBM Granite、MiniMax", "GPT-2 的初始化"],
  },
  "stochastic-depth": {
    plain: "一個團隊如果每次都全員到齊，大家會習慣依賴某幾個人，有人請假就停擺。訓練很深的網路也有類似的問題。Stochastic depth 在每次練習時，隨機讓幾個人休息，剩下的人照樣要完成工作。練久了，每個人都能獨當一面，練習也比較快。正式上場時全員出動，表現更好；真的要縮編，拿掉幾個人也不會垮。",
    uses: ["ViT、ConvNeXt 等影像模型的訓練（常寫成 drop path）", "wav2vec 2.0 等語音模型的 LayerDrop", "大型 LLM 的預訓練很少用，因為資料量大，overfitting 較少"],
  },
  highway: {
    plain: "2015 年以前，網路超過二三十層就很難訓練，因為資訊每過一層都要被改寫一次，最後面目全非。Highway Network 在每一層旁邊蓋了一條高速公路，並在入口放一個閘門：需要加工的資訊下交流道處理，不需要的直接開過去。後來的 ResNet 發現閘門可以拿掉，兩邊直接相加就好，也就是現在每個模型都在用的 residual connection。",
    uses: ["歷史上第一批能直接訓練上百層的網路", "ELMo 等早期語言模型的字元編碼部分"],
  },
  laurel: {
    plain: "Residual 的捷徑像一條只能直走的走廊，所有的修改都要靠旁邊的 attention 和 FFN 完成，連很簡單的調整也要動用它們。LAuReL 在走廊上放一個小櫃台，專門處理簡單的事，例如把某些數字稍微放大、把兩個特徵對調。大部門就不用分心處理雜事，而小櫃台只要非常少的人力。",
    uses: ["Google 的研究，在 ResNet-50 和 10 億、40 億參數的 LLM 上測試"],
  },
  "selective-attn": {
    plain: "讀到「歐巴馬」時，模型會把「歐」「巴」「馬」三個字的意思合在「馬」這個位置，前面兩個字其實可以不看了，但一般的 attention 還是會分一些注意力給它們。Selective Attention 讓每個字有權利在前面的字上貼一張「已處理」的便條，貼的人越多，後面的字就越不會再去看它。像整理桌面，用完的文件收起來，比較容易找到還需要的。",
    uses: ["Google 的研究，在小型語言模型上驗證", "「被遮蔽就可以丟掉」的想法和 KV cache 淘汰方法相通"],
  },
  mta: {
    plain: "在一本書裡找「愛麗絲遇到兔子」的段落，一般的 attention 像兩個人分頭找：一個人標出所有愛麗絲，另一個標出所有兔子，但沒有人負責看哪裡兩個同時出現。MTA 把兩份標記疊在一起，再看每個標記的附近有沒有另一個標記。附近同時有好幾個記號的地方，就是真正要找的段落。",
    uses: ["Meta 的研究，在 8.8 億參數的模型和長文查找任務上驗證"],
  },
  linformer: {
    plain: "一份一萬字的會議紀錄，每個人發言前都要從頭看一遍，實在太慢。Linformer 先請人把整份紀錄濃縮成 256 條重點，之後每個人只看這 256 條。因為會議內容本來就有很多重複，濃縮後損失不大。缺點是濃縮的人必須看完整場會議才能動筆，所以不適合「一邊開會、一邊寫」的文字生成。",
    uses: ["長文分類等 encoder 任務的研究", "生成式 LLM 幾乎不用"],
  },
  performer: {
    plain: "全班每兩個人都要互相打分數，一百個人就要打一萬次。Performer 改請幾十位評審，每位評審用自己的標準替每個人打一次分數。兩個人合不合，只要比較他們從各評審拿到的分數像不像。評審是隨機找的，人數越多，結果越接近真正的互評，但總次數只和人數成正比，不用再兩兩比較。",
    uses: ["蛋白質序列等很長的輸入", "說明 linear attention 和 softmax 關係的重要理論工作"],
  },
  reformer: {
    plain: "在一萬人裡找和自己興趣最像的人，逐一詢問太慢。Reformer 先請每個人依興趣站到不同的角落，之後只和同一個角落的人聊。偶爾有人站錯邊，所以換幾種分法多做幾次。它的另一個巧思是記帳的方式：每一步都能從結果倒推回去，不用把每一步的草稿都留著，訓練很深的模型時省下大量記憶體。",
    uses: ["早期處理長序列的研究（約 64K token）", "依內容挑 token 的想法延續到 MoBA、NSA 和 KV 檢索"],
  },
  hyena: {
    plain: "Attention 像開會時每個人都和其他人一對一討論，很準但很花時間。卷積像廣播：每個人的話照固定的規則傳給後面的人，越遠聽到的越弱，不管內容是什麼。Hyena 讓廣播可以傳得和整段序列一樣遠，每個人再依自己的需要決定要聽進多少。廣播有快速的計算方法，所以序列越長，省得越多。",
    uses: ["StripedHyena 7B", "處理 DNA 序列的 HyenaDNA 和 Evo 系列"],
  },
  "log-linear": {
    plain: "寫日記時，如果一輩子只有一頁紙，寫到後來全部疊在一起，什麼都看不清。如果每天都用新的一頁，又多到翻不完。Log-linear attention 的做法像人的記憶：今天的事一頁、這週一頁、這個月一頁、今年一頁。越近的事記得越細，越遠的事只留大意，總頁數很少，想找最近的細節也還找得到。",
    uses: ["研究，在 Gated DeltaNet 和 Mamba-2 上驗證"],
  },
  "infini-attn": {
    plain: "讀一套十集的小說，不可能每讀一頁都把前面九集重新翻一遍。人會仔細讀手上這一章，前面的情節則靠腦中的印象。Infini-attention 就是這樣：目前這一段用完整的 attention 仔細看，讀完的內容收進一本固定大小的摘要簿，之後需要時再查。每個 head 自己決定要多看手上的內容，還是多看摘要簿。",
    uses: ["Google 的研究：100 萬 token 的密碼查找、50 萬字的書籍摘要", "「同一層同時有近處 attention 和固定記憶」的想法延續到 Titans、Ark"],
  },
  "test-time-memory": {
    plain: "考試前有兩種準備方法：把課本整本帶進考場慢慢翻（attention 加 KV cache），或是真的把內容讀進腦袋。TTT 選第二種：模型裡有一個小小的「腦袋」，每讀一段就自己出題、自己訂正，讀完就記住了。Titans 再加上人類記憶的特點：越意外的事記得越清楚，不重要的事慢慢忘掉。這個小腦袋的大小固定，讀再長也不會變大。",
    uses: ["TTT-Linear / TTT-MLP：1.25 億到 13 億參數的研究模型", "Google 的 Titans 和後續研究"],
  },
  fp64: {
    plain: "有些計算要連續做幾百萬步，每一步的小誤差會越滾越大，例如模擬天氣或行星軌道，這時需要非常細的刻度。FP64 就像精密到奈米的尺。但語言模型的權重比較像憑感覺調的音量，用奈米尺去量沒有意義，只會讓檔案變大、計算變慢，所以實際上很少用到它。",
    uses: ["科學計算、數值驗證", "NumPy 和 Python 的預設浮點數", "偶爾用來預先計算 RoPE 頻率"],
  },
  tf32: {
    plain: "很多舊程式都用 FP32 計算，想變快又不想改寫成 BF16。TF32 像是餐廳的備料方式：倉庫裡的食材照舊存放，送進廚房時才切成好處理的大小，煮完再裝回原本的容器。使用者看到的仍然是 FP32，只有矩陣乘法那一步偷偷用較少的位數，換到快好幾倍的速度。",
    uses: ["A100 之後的 NVIDIA GPU", "還沒改用 BF16 的 FP32 訓練程式"],
  },
  "fp8-variants": {
    plain: "兩本密碼本都寫著「8 位數字」，但同一個代號在這本是 1、在那本是 2，拿錯就全部算錯。FP8 只有 256 個代號，每家廠商對怎麼分配有不同的想法：要不要留一個給「無限大」、要不要有「負零」。所以看到 FP8 時，還要看後面的 FN、FNUZ 等後綴，才知道該用哪一本密碼本。",
    uses: ["E4M3FN、E5M2：NVIDIA H100 之後", "E4M3FNUZ、E5M2FNUZ：AMD MI300 系列", "safetensors、ONNX、PyTorch 都把它們列成不同的型別"],
  },
  fp6: {
    plain: "FP8 的品質好但比較大，FP4 很小但有時會掉分，中間有沒有折衷？FP6 就像衣服的 M 號：比 L 號省四分之一的布，又不像 S 號那麼緊。問題是記憶體的格子都是 8 的倍數，6 bit 放進去會有空隙，要四個數字合起來才剛好裝滿三格，搬運時多一道拆裝的手續，所以比較少見。",
    uses: ["OCP Microscaling 標準的一部分", "AMD MI350 系列的 MXFP6", "safetensors 和 ONNX 都有 F6 型別"],
  },
  e8m0: {
    plain: "用很小的格式存數字時，每一組都要附一張紙條，寫著「全部放大幾倍」。如果倍率可以是任何數字，乘法就要花很多電路。E8M0 規定倍率只能是 1、2、4、8 或二分之一、四分之一這種 2 的次方，就像影印機只有「放大一倍」和「縮小一半」的按鈕：操作很快，但尺寸不一定剛好。",
    uses: ["MXFP8、MXFP6、MXFP4、MXINT8 的 scale", "DeepSeek V3.1 起的權重 scale（UE8M0）", "gpt-oss 的 MXFP4 權重"],
  },
  "mx-formats": {
    plain: "拍團體照時，如果全校一起拍，有一個人站得特別近，其他人就會小到看不清楚。改成每 32 個人拍一張，每張照片自己調整焦距，影響就只限於那一張。MX 格式就是這樣：每 32 個數字一組，各有自己的縮放倍率。各家硬體公司講好用同一套規格，同一份權重就能在不同廠牌的晶片上使用。",
    uses: ["gpt-oss、Amazon Ergo 的 MXFP4 權重", "NVIDIA Blackwell、AMD MI350 系列的硬體支援", "PyTorch、ONNX、safetensors 都有對應的型別"],
  },
  bfp: {
    plain: "一般的浮點數像每件商品都標自己的幣別，結帳時要一件一件換算。Block floating point 規定同一籃的商品都用同一種單位，例如全部以「百元」計，價錢只寫前面的數字，加總就變得很快。缺點是籃子裡如果有一台電視和一顆糖果，用百元當單位，糖果的價錢就變成 0 了。",
    uses: ["AMD Ryzen AI 的 NPU（Block FP16）", "Tenstorrent 加速卡（BFP8、BFP4）", "Microsoft Project Brainwave（MSFP）"],
  },
  posit: {
    plain: "寫地址時，附近的地方只要寫「隔壁巷子 3 號」，就能說得很精確；遙遠的地方只能寫「某國某市」，細節就省略了。Posit 用同樣的字數，讓常用的、接近 1 的數字寫得很細，很少出現的極端數字只寫個大概。一般浮點數則是每一欄長度固定，不管遠近都寫得一樣詳細。",
    uses: ["學術研究、FPGA 和少數 RISC-V 處理器", "主流 GPU 和語言模型的 checkpoint 都不使用"],
  },
  "small-int": {
    plain: "整數格式就是把尺分成幾格。INT8 有 256 格，INT4 有 16 格，INT2 只剩 4 格，量出來的長度很粗糙，要靠很多技巧補救。另一頭的 INT32 有四十幾億格，不是拿來省空間的，而是像收銀機的總額欄：每件商品的價錢很小，但幾百件加起來會超過小格子，所以總額一定要用大的欄位。",
    uses: ["INT2、INT3：EfficientQAT、GPTQ 等極低位元的研究", "INT32：INT8 矩陣乘法的累加、bias", "I32：GPTQ、AWQ 打包後的權重"],
  },
  ternary: {
    plain: "一般的權重像音量旋鈕，可以轉到任何位置。三元權重只留三個檔位：加、不理會、減。單看一個很粗糙，但幾十億個合起來仍然能表達複雜的東西，前提是模型從一開始就用這種方式學習。好處是計算時完全不用乘法，只要把數字加起來或減掉，普通的 CPU 也能跑得動。",
    uses: ["Microsoft BitNet b1.58 2B4T", "llama.cpp 的 TQ1_0、TQ2_0、PTQ1_0", "bitnet.cpp 在 CPU 上推論"],
  },
  "ggml-lowbit": {
    plain: "把照片壓到只剩黑和白兩種顏色，一般的照片會糊成一團，但如果原本就是用黑白兩色畫的剪紙，就一點損失也沒有。Q1_0 就是這樣的格式：每個權重只記「正」或「負」，非常小，但只適合從一開始就用正負兩種值訓練出來的模型。Q2_0 多了兩種顏色，也是同樣的道理。",
    uses: ["PrismML 的 Bonsai 系列等 1-bit 模型", "手機、瀏覽器等記憶體很小的環境"],
  },
  "ggml-types": {
    plain: "下載 GGUF 模型時，會看到 Q4_K_M、IQ3_XXS、Q8_0 等一長串選項，很難知道差在哪裡。可以把它們想成咖啡的杯型和做法：數字是杯子的大小，後面的字母是沖泡的方式，同樣大小也有不同的味道。ggml 把每一種做法編號，寫在每個 tensor 旁邊，程式讀到編號，就知道該怎麼把權重還原。",
    uses: ["llama.cpp、Ollama、LM Studio 讀取的每個 GGUF 檔案"],
  },
};
