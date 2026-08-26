## 实验规则
1. 所有代码，实验结果，必须存储在 code文件夹中
2. 实验报告必须存储在 report文件夹中
3. 实验报告必须包含实验目的，实验原理，实验步骤，实验结果，实验配置(模型，测试集，测试参数，测试工具,等)等内容
4. acc测试实用lm_eval测试ARC-C, ARC-E, HellaSwag, LAMBADA, PIQA,  WinoGrande
5. ppl测试，seqlength=2048
6. 每一次测试，实验结果汇总，report写作，文件名要包含日期时间


## 论文写作规则
1. 论文必须包含摘要，关键词，正文，参考文献等内容
2. 论文正文必须包含引言，相关工作，方法，实验，结论等内容
3. 论文必须使用LaTeX模板撰写，模板文件存储在 template文件夹中
4. 论文abstract, introduction, related work, method, experiment, conclusion等内容必须分文件填写，统一放到文件夹./sec中
5. 论文必须包含文件夹reviews,sec,tab,img,code,docs,appendix,template等，对应相关文件放置到对应文件夹中
6. 论每个版本通过xx_v1.tex, xx_v2.tex, xx_v3.tex等命名，版本号递增
7. 论文必须包含一个papers文件夹，用来存储所有版本论文中文md版本paper_zh_v1.md, paper_zh_v2.md, paper_zh_v3.md等，版本号递增