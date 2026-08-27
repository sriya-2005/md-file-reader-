# DataX Configurations

## Overview

DataX configuration is typically performed by a **Client Admin**.

### Available Configurations

DataX has three primary configuration types:

-   **Data Connectors** -- connection/authentication to external
    systems\
-   **Data Formats** -- parsing/mapping/validation rules\
-   **Data Sets** -- logical container linking formats

### Navigation

-   Admin \> DataX \> Data Connectors\
-   Admin \> DataX \> Data Formats\
-   Admin \> DataX \> Data Sets

------------------------------------------------------------------------

# Data Connectors

## Purpose

Stores connection and authentication details for external systems.

## Common Types

-   Connector Type: Source, Target, Both\
-   Categories: HTTP, Database, Email, Object Storage, SFTP

## Configuration Areas

  Area                 Description
  -------------------- -----------------------
  Connection Details   Host, port, URL, etc
  Authentication       Basic, OAuth, API Key
  Fetch Details        Cron scheduling

## Lifecycle

1.  Create connector\
2.  Validate connection\
3.  Configure cron (if source)\
4.  Reuse in formats

------------------------------------------------------------------------

# Connector Types

## HTTP Connector

-   Base URL\
-   Headers\
-   Auth (Bearer, OAuth)

## Database Connector

-   Host, Port\
-   DB Type\
-   Credentials

## Email Connector

-   SMTP/IMAP\
-   Email ID

## Object Storage

-   Bucket\
-   Prefix\
-   Region

## SFTP

-   Host\
-   Port\
-   Directory

------------------------------------------------------------------------

# Data Formats

## Purpose

Defines parsing, transformation, and validation rules.

## Key Features

-   Supports CSV, JSON, XML\
-   Field mapping\
-   Transformations

## Core Configuration

-   Source Connector\
-   Sink Connector\
-   File Type\
-   Name Pattern\
-   Allowed Extensions

------------------------------------------------------------------------

# Readers

-   CSV Reader\
-   XLS/XLSX Reader\
-   JSON Reader\
-   Grok Reader\
-   SWIFT Readers

------------------------------------------------------------------------

# Transformations

Common transformations:

-   Add Field Alias\
-   Format Amount\
-   Format Date/Time\
-   Add Default Value\
-   Map Values\
-   Remove Quotes\
-   Replace Characters\
-   Compute Checksum\
-   Mask Fields\
-   Split Fields

------------------------------------------------------------------------

# Writers

## JDBC Writer

-   Uses SQL INSERT queries

------------------------------------------------------------------------

# Data Sets

## Purpose

Logical container for ingested data.

## Configuration

-   Dataset ID\
-   Name\
-   Linked Data Formats

## Steps

1.  Create dataset\
2.  Add formats\
3.  Save

------------------------------------------------------------------------

# Notes

-   Data Formats must be linked to Data Sets\
-   Connectors can be reused\
-   Deletion may be blocked if dependencies exist
