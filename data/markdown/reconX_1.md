# Introduction

## What is Reconciliation?

Reconciliation is the process of comparing two or more sets of data to ensure they match, and investigating any differences.

## Reconciliation Scenario

Let us assume the following data points exist across two statements: Source A shows Transaction ID TXN_99 with an amount of ₹5,000, and Source B shows the same Transaction ID TXN_99 with an amount of ₹5,000. Since both amounts match, the result is Matched.

If Source B instead reflects ₹4,800 against the same transaction, the system identifies a variance of ₹200. This record is then moved to an Open status for exception handling. A discrepancy of ₹200 that needs investigation is called an exception or a break.

## Why is Reconciliation Important?

Reconciliation improves accuracy by ensuring financial records are correct and trustworthy, preventing costly errors in reporting; organizations that reconcile consistently see error rates drop by 95%. It also supports fraud detection by identifying unauthorized transactions or anomalies early, reducing financial exposure, which cuts fraud losses by 70%. Banks and financial institutions are legally required to reconcile as part of regulatory compliance, and failing to do so risks penalties. Reconciliation supports decision making, since accurate and timely data enables confident business decisions and increases decision speed by 3 times. It also improves audit readiness, because clean, reconciled records with a full audit trail simplify internal and external audits and reduce audit preparation time by 60%.

## What is ReconX?

ReconX is SAYA's intelligent reconciliation engine that automates the comparison and matching of data from multiple sources. Instead of manually comparing spreadsheets row by row, ReconX does it automatically in seconds.

## The ReconX Advantage

Manual reconciliation typically takes 15 to 20 minutes per 100 records. ReconX processes over 10,000 records in under 30 seconds.

### Key Capabilities

ReconX's Automated Matching capability compares thousands of records in seconds using configurable rules, reducing operational overhead by up to 80%. Its AI-Powered Suggestions use machine learning to identify likely matches even when data isn't perfect, increasing auto-match rates by 15 to 25%. ReconX supports Multiple Match Types, including 1-to-1, 1-to-many, many-to-1, and many-to-many matching for complex business scenarios. Its N-Way Reconciliation feature can compare 3 or more data sources simultaneously for multi-party settlement reconciliation. Rule Optimization uses AI to automatically tune matching rules based on an organization's data patterns. Exception Management routes unmatched items to ResolveX for structured investigation. ReconX also maintains an Audit Trail, a complete and immutable history of all matching decisions kept for compliance.

Without ReconX, teams reconcile manually in Excel using VLOOKUP formulas, which is prone to copy-paste errors and takes 4 to 8 hours daily; exceptions are then chased over email, which gets lost in inboxes and leaves no audit trail, so the day may or may not end reconciled, with no metrics to show for it. With ReconX, Bank File and ERP Export data are ingested automatically through DataX, then matched by the ReconX engine using rule-based and AI-assisted logic in under 30 seconds, resulting in about 95% of records auto-matched and the remaining 5% routed to ResolveX for review.

Most organizations see auto-match rates of 70 to 85% on day one. With AI optimization, this typically increases to 90 to 95% within 2 to 4 weeks.

## Architecture Overview

ReconX is designed as an intelligent, high-performance reconciliation engine that integrates seamlessly with the SAYA Platform.

### System Components

ReconX consists of:

- The Reconciliation Engine, the core matching system, which supports three algorithms: IN_MEMORY, a traditional algorithm that loads all records and is best for datasets under 10,000 records; PARTIAL_FETCH, an optimized algorithm using dynamic queries that is best for datasets over 10,000 records; and Multi-Match, which performs N-way matching across multiple data sources with aggregation support.
- The Recon Optimizer, an AI/ML service that analyzes data patterns and automatically generates optimized matching rules.
- The Autonomous Tolerance Calibrator, or ATC, a machine learning component that computes optimal tolerance values by analyzing manual matching patterns with outlier removal.
- The Workspace UI, a React-based user interface for daily operations, manual linking/delinking, and exception management.
- The Integration Layer, which connects to other SAYA modules: DataX for data ingestion and preprocessing, ResolveX for exception workflow escalation, and PlatformX for authentication and authorization.

### Data Flow

Reconciliation data flows from two data sources, typically CSV files, into DataX for upload and validation. From there it passes into the ReconX Engine, which applies rules-based and ML-enhanced matching with configurable tolerance. The engine produces Matched Records, typically 90 to 95% of the total, and Open Records, typically 5 to 10% of the total. Open Records go to Manual Review, where a user can link the records, investigate further, or send the item to ResolveX.

### Integration Points

ReconX integrates with other SAYA Platform modules. Through DataX Integration, it ingests CSV files via workspace upload or automated ETL, validates data formats against Data Set definitions, and provides data preprocessing and transformation. Through ResolveX Integration, it receives unmatched or exception records via a "Send to ResolveX" action and routes exceptions to configured workflows for investigation, supporting workflow-based resolution with approval chains. Through PlatformX Integration, it handles authentication and authorization via SAYA IAM, role-based access control for Operations User and Admin roles, department-based data segregation, and audit logging for compliance.

### Performance Characteristics

ReconX reconciles over 10,000 records in under 30 seconds. Its auto-match rate is 70 to 85% on day one, rising to 90 to 95% with ML optimization. Algorithm selection between IN_MEMORY and PARTIAL_FETCH is automatic, based on dataset size and configuration. ReconX scales using thread-pool-based parallel processing with grid partitioning.

## Prerequisites

Before using ReconX, a user needs PlatformX access, meaning a user account with an appropriate role such as Operations User or Admin. The Data Sources for the sources to be reconciled must already be configured as Data Sets in Admin. Data files must be ready as CSV files with headers matching the Data Set column definitions. At least one Ops Process must be created linking the relevant Data Sets. Users who don't have data yet can use the sample CSV templates provided in the workspace to test reconciliation flows.

## Getting Started

To get started with ReconX: first, configure the Ops Process by defining which two data sources to compare. Second, upload CSV files for both data sources in the workspace. Third, run the Recon Optimizer so AI can analyze the data and suggest matching rules. Fourth, review and adjust the auto-generated rules, or create custom matching criteria. Fifth, execute the reconciliation by clicking Reconcile and reviewing the resulting matches and exceptions.

Administrators should start with steps one through four, covering configuration and rule setup. Operations Users can jump straight to step five once an admin has completed the initial setup.

## Who Should Use This Manual

Operations Users should focus on the Workspace, Actions, and Daily Operations sections. Operations Managers should focus on Monitoring, Reports, and Team Performance. Client Admins should focus on Configuration, Rules, and Optimization. A fresher or new joiner should read the manual sequentially starting from the Introduction.
