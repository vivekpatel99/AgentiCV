flowchart TD
    A[input: job link] --> B1[fetch_web_info: extract job data]
    A --> B2[fetch_CV_info: load CV data]
    B1 --> C[analyze_match: analyze job-CV alignment]
    B2 --> C
    C --> D[plan_strategy: determine customization strategy]
    D --> E1[generate_cover_letter: create cover letter]
    D --> E2[generate_CV: customize CV]
    E1 --> F1[evaluate_cover_letter: validate cover letter]
    E2 --> F2[evaluate_CV: validate CV]
    F1 --> G[final_review: comprehensive quality check]
    F2 --> G
    G --> H[save_data: save generated documents]
    F1 -- needs revision --> E1
    F2 -- needs revision --> E2
    F1 -- failed --> ErrorHandler[error_handler: handle errors]
    F2 -- failed --> ErrorHandler
