# Evaluation Results — Sarkar Replication (arXiv:2501.17397)

- **Model:** `gemini-3.5-flash-lite` (same model across all 3 conditions)
- **Dataset:** 50 SQuAD v1.1 dev passages (seed 42), 7 held-out few-shot pairs, TF-IDF top-1 retrieval
- **Metric:** Pure-Python token-level ROUGE-L F1 (0–100%, unstemmed, single reference question)

## Automated Comparison

| Condition | N | Mean ROUGE-L F1 (%) |
| :--- | :---: | :---: |
| ICL (k=7) | 50 | 27.13 |
| RAG (top-1, zero-shot) | 50 | 25.50 |
| Hybrid (k=7 + top-1) | 50 | 25.71 |

## Honest Failure Mode

Retrieval often added nothing. TF-IDF top-1 usually returned a sibling paragraph from the same article, and on several passages the hybrid question came out identical to the ICL question — the retrieved context didn't change the output. Where it did change things, questions skewed toward the easiest fact in the passage (e.g. "What is the longest river in Germany?" from a paragraph about tributaries and discharge) instead of the more specific point the reference question targets. That likely caps hybrid's ROUGE-L here: answerable, but shallow.

A second failure mode is subtle factual misframing (item #3, `Teacher`, rated 2/5): the hybrid question asks *"What alternative to formal education is mentioned as taking place in some countries?"*, whereas the passage explicitly calls home schooling a form of formal education (*"In some countries, formal education can take place through home schooling"*), contrasting it with informal learning.

## Human Answerability Ratings (10 Hybrid Questions)

Rate each question from **1** (unanswerable from the target passage) to **5** (clearly answerable from the target passage).

| # | Idx | Article | Hybrid Question | Answerability (1-5) | Notes |
| :---: | :---: | :--- | :--- | :---: | :--- |
| 1 | 0 | Steam_engine | How do virtually all nuclear power plants generate electricity? | 4 |  |
| 2 | 5 | University_of_Chicago | How many courses are required under the Core as of the 2013-2014 school year? | 4 |  |
| 3 | 10 | Teacher | What alternative to formal education is mentioned as taking place in some countries? | 2 | Misframes home schooling as an alternative to formal education; passage calls it a form of it |
| 4 | 15 | Scottish_Parliament | What type of projects do private bills normally relate to? | 4 |  |
| 5 | 20 | Victoria_(Australia) | Where is the majority of Victoria's population concentrated? | 3 |  |
| 6 | 25 | Force | What phenomenon is demonstrated by the failure of many searches for free quarks? | 4 |  |
| 7 | 30 | Sky_(United_Kingdom) | What new name did Microsoft announce for SkyDrive in January 2014? | 3 |  |
| 8 | 35 | French_and_Indian_War | What was the population of European settlers in the French North American colonies at the start of the war? | 4 |  |
| 9 | 40 | Super_Bowl_50 | Which Super Bowl MVPs appeared via video during the pregame ceremony of Super Bowl 50? | 3 |  |
| 10 | 45 | Black_Death | What source do researchers usually use to extrapolate estimates of plague victims? | 4 |  |

**Mean answerability (10 hybrid questions):** 3.50 / 5.0

<details>
<summary>Target passages &amp; reference questions for rating</summary>

### 1. [0] Steam_engine

- **Retrieved:** `Steam_engine` (cosine=`0.3923`)
- **Reference Q:** What do nuclear power plants heat to create electricity?
- **Hybrid Q:** How do virtually all nuclear power plants generate electricity?

> Virtually all nuclear power plants generate electricity by heating water to provide steam that drives a turbine connected to an electrical generator. Nuclear-powered ships and submarines either use a steam turbine directly for main propulsion, with generators providing auxiliary power, or else employ turbo-electric transmission, where the steam drives a turbo generator set with propulsion provided by electric motors. A limited number of steam turbine railroad locomotives were manufactured. Some non-condensing direct-drive locomotives did meet with some success for long haul freight operations in Sweden and for express passenger work in Britain, but were not repeated. Elsewhere, notably in the U.S.A., more advanced designs with electric transmission were built experimentally, but not reproduced. It was found that steam turbines were not ideally suited to the railroad environment and these locomotives failed to oust the classic reciprocating steam unit in the way that modern diesel and electric traction has done.[citation needed]

### 2. [5] University_of_Chicago

- **Retrieved:** `University_of_Chicago` (cosine=`0.2789`)
- **Reference Q:** What is the name of the university's core curriculum?
- **Hybrid Q:** How many courses are required under the Core as of the 2013-2014 school year?

> Undergraduate students are required to take a distribution of courses to satisfy the university's core curriculum known as the Common Core. In 2012-2013, the Core classes at Chicago were limited to 17 students, and are generally led by a full-time professor (as opposed to a teaching assistant). As of the 2013–2014 school year, 15 courses and demonstrated proficiency in a foreign language are required under the Core. Undergraduate courses at the University of Chicago are known for their demanding standards, heavy workload and academic difficulty; according to Uni in the USA, "Among the academic cream of American universities – Harvard, Yale, Princeton, MIT, and the University of Chicago – it is UChicago that can most convincingly claim to provide the most rigorous, intense learning experience."

### 3. [10] Teacher

- **Retrieved:** `Teacher` (cosine=`0.236`)
- **Reference Q:** Who is most likely to teach a child at home?
- **Hybrid Q:** What alternative to formal education is mentioned as taking place in some countries?

> In some countries, formal education can take place through home schooling. Informal learning may be assisted by a teacher occupying a transient or ongoing role, such as a family member, or by anyone with knowledge or skills in the wider community setting.

### 4. [15] Scottish_Parliament

- **Retrieved:** `Scottish_Parliament` (cosine=`0.3904`)
- **Reference Q:** What is set up to scrutinize private bills submitted by party outsiders?
- **Hybrid Q:** What type of projects do private bills normally relate to?

> A further type of committee is normally set up to scrutinise private bills submitted to the Scottish Parliament by an outside party or promoter who is not a member of the Scottish Parliament or Scottish Government. Private bills normally relate to large-scale development projects such as infrastructure projects that require the use of land or property. Private Bill Committees have been set up to consider legislation on issues such as the development of the Edinburgh Tram Network, the Glasgow Airport Rail Link, the Airdrie-Bathgate Rail Link and extensions to the National Gallery of Scotland.

### 5. [20] Victoria_(Australia)

- **Retrieved:** `Victoria_(Australia)` (cosine=`0.3669`)
- **Reference Q:** Where in Australia is Victoria located?
- **Hybrid Q:** Where is the majority of Victoria's population concentrated?

> Victoria (abbreviated as Vic) is a state in the south-east of Australia. Victoria is Australia's most densely populated state and its second-most populous state overall. Most of its population is concentrated in the area surrounding Port Phillip Bay, which includes the metropolitan area of its capital and largest city, Melbourne, which is Australia's second-largest city. Geographically the smallest state on the Australian mainland, Victoria is bordered by Bass Strait and Tasmania to the south,[note 1] New South Wales to the north, the Tasman Sea to the east, and South Australia to the west.

### 6. [25] Force

- **Retrieved:** `Force` (cosine=`0.2902`)
- **Reference Q:** What does stong force act upon?
- **Hybrid Q:** What phenomenon is demonstrated by the failure of many searches for free quarks?

> The strong force only acts directly upon elementary particles. However, a residual of the force is observed between hadrons (the best known example being the force that acts between nucleons in atomic nuclei) as the nuclear force. Here the strong force acts indirectly, transmitted as gluons, which form part of the virtual pi and rho mesons, which classically transmit the nuclear force (see this topic for more). The failure of many searches for free quarks has shown that the elementary particles affected are not directly observable. This phenomenon is called color confinement.

### 7. [30] Sky_(United_Kingdom)

- **Retrieved:** `Sky_(United_Kingdom)` (cosine=`0.1714`)
- **Reference Q:** when did the English High court find Microsoft's use of the term "SkyDrive" infringed on Sky's right?
- **Hybrid Q:** What new name did Microsoft announce for SkyDrive in January 2014?

> In July 2013, the English High Court of Justice found that Microsoft’s use of the term "SkyDrive" infringed on Sky’s right to the "Sky" trademark. On 31 July 2013, BSkyB and Microsoft announced their settlement, in which Microsoft will not appeal the ruling, and will rename its SkyDrive cloud storage service after an unspecified "reasonable period of time to allow for an orderly transition to a new brand," plus "financial and other terms, the details of which are confidential". On 27 January 2014, Microsoft announced "that SkyDrive will soon become OneDrive" and "SkyDrive Pro" becomes "OneDrive for Business".

### 8. [35] French_and_Indian_War

- **Retrieved:** `French_and_Indian_War` (cosine=`0.4721`)
- **Reference Q:** When was the French and Indian War?
- **Hybrid Q:** What was the population of European settlers in the French North American colonies at the start of the war?

> The French and Indian War (1754–1763) was the North American theater of the worldwide Seven Years' War. The war was fought between the colonies of British America and New France, with both sides supported by military units from their parent countries of Great Britain and France, as well as Native American allies. At the start of the war, the French North American colonies had a population of roughly 60,000 European settlers, compared with 2 million in the British North American colonies. The outnumbered French particularly depended on the Indians. Long in conflict, the metropole nations declared war on each other in 1756, escalating the war from a regional affair into an intercontinental conflict.

### 9. [40] Super_Bowl_50

- **Retrieved:** `Super_Bowl_50` (cosine=`0.5011`)
- **Reference Q:** Who was the Most Valuable Player of Super Bowl II?
- **Hybrid Q:** Which Super Bowl MVPs appeared via video during the pregame ceremony of Super Bowl 50?

> In honor of the 50th Super Bowl, the pregame ceremony featured the on-field introduction of 39 of the 43 previous Super Bowl Most Valuable Players. Bart Starr (MVP of Super Bowls I and II) and Chuck Howley (MVP of Super Bowl V) appeared via video, while Peyton Manning (MVP of Super Bowl XLI and current Broncos quarterback) was shown in the locker room preparing for the game. No plans were announced regarding the recognition of Harvey Martin, co-MVP of Super Bowl XII, who died in 2001.

### 10. [45] Black_Death

- **Retrieved:** `Black_Death` (cosine=`0.2582`)
- **Reference Q:** What is as important as identifying plague symptoms?
- **Hybrid Q:** What source do researchers usually use to extrapolate estimates of plague victims?

> It is recognised that an epidemiological account of the plague is as important as an identification of symptoms, but researchers are hampered by the lack of reliable statistics from this period. Most work has been done on the spread of the plague in England, and even estimates of overall population at the start vary by over 100% as no census was undertaken between the time of publication of the Domesday Book and the year 1377. Estimates of plague victims are usually extrapolated from figures from the clergy.

</details>
