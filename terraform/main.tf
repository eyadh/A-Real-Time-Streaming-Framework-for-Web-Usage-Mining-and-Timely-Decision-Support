terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws    = { source = "hashicorp/aws", version = "~> 5.60" }
    random = { source = "hashicorp/random", version = "~> 3.6" }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project   = "rtbi-paper1"
      ManagedBy = "terraform"
      Campaign  = var.campaign
    }
  }
}

data "aws_availability_zones" "available" { state = "available" }

data "aws_caller_identity" "current" {}

resource "random_id" "suffix" { byte_length = 3 }

locals {
  name = "rtbi-${var.campaign}-${random_id.suffix.hex}"
}

# ---------------------------------------------------------------- networking
# Dedicated VPC. Do not put a latency benchmark in a shared VPC with other traffic.
resource "aws_vpc" "this" {
  cidr_block           = "10.42.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = local.name }
}

resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.this.id
  cidr_block              = "10.42.1.0/24"
  availability_zone       = data.aws_availability_zones.available.names[0]
  map_public_ip_on_launch = true
  tags                    = { Name = "${local.name}-public" }
}

resource "aws_internet_gateway" "this" {
  vpc_id = aws_vpc.this.id
  tags   = { Name = local.name }
}

resource "aws_route_table" "public" {
  vpc_id = aws_vpc.this.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.this.id
  }
  tags = { Name = "${local.name}-public" }
}

resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}

# No inbound rules at all. Access is via SSM Session Manager, which needs egress only.
# An open SSH port is both an unnecessary risk and a source of measurement noise.
resource "aws_security_group" "host" {
  name        = "${local.name}-host"
  description = "egress only; access via SSM"
  vpc_id      = aws_vpc.this.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  tags = { Name = local.name }
}

# S3 gateway endpoint: result uploads skip the internet gateway entirely. This removes a
# multi-GB NAT/IGW data-processing charge from the cost model and stops the upload from
# competing with the experiment for network capacity.
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.this.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.public.id]
}

# ---------------------------------------------------------------- results bucket
resource "aws_s3_bucket" "results" {
  bucket        = "${local.name}-results"
  force_destroy = var.force_destroy_results
}

resource "aws_s3_bucket_public_access_block" "results" {
  bucket                  = aws_s3_bucket.results.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "results" {
  bucket = aws_s3_bucket.results.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_versioning" "results" {
  bucket = aws_s3_bucket.results.id
  versioning_configuration { status = "Enabled" }
}

# ---------------------------------------------------------------- IAM
data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "host" {
  name               = "${local.name}-host"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.host.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

data "aws_iam_policy_document" "s3" {
  statement {
    sid       = "ReadDataset"
    actions   = ["s3:GetObject", "s3:ListBucket"]
    resources = [var.dataset_bucket_arn, "${var.dataset_bucket_arn}/*"]
  }
  statement {
    sid       = "WriteResults"
    actions   = ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListBucket", "s3:GetObject"]
    resources = [aws_s3_bucket.results.arn, "${aws_s3_bucket.results.arn}/*"]
  }
}

resource "aws_iam_role_policy" "s3" {
  name   = "${local.name}-s3"
  role   = aws_iam_role.host.id
  policy = data.aws_iam_policy_document.s3.json
}

# The campaign stops its own host when it finishes. AmazonSSMManagedInstanceCore does NOT
# grant ec2:StopInstances, so without this the stop call fails with AccessDenied and the
# instance bills until someone notices -- on a dedicated .metal host that is expensive.
# Scoped by tag so this role cannot stop anything outside the testbed.
data "aws_iam_policy_document" "selfstop" {
  statement {
    sid       = "StopOwnInstance"
    actions   = ["ec2:StopInstances"]
    resources = ["arn:aws:ec2:${var.region}:${data.aws_caller_identity.current.account_id}:instance/*"]
    condition {
      test     = "StringEquals"
      variable = "ec2:ResourceTag/Project"
      values   = ["rtbi-paper1"]
    }
  }
  statement {
    sid       = "DescribeForSanityCheck"
    actions   = ["ec2:DescribeInstances", "ec2:DescribeTags"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "selfstop" {
  name   = "${local.name}-selfstop"
  role   = aws_iam_role.host.id
  policy = data.aws_iam_policy_document.selfstop.json
}

resource "aws_iam_instance_profile" "host" {
  name = "${local.name}-host"
  role = aws_iam_role.host.name
}

# ---------------------------------------------------------------- compute
data "aws_ami" "al2023" {
  most_recent = true
  owners      = ["amazon"]
  filter {
    name   = "name"
    values = ["al2023-ami-2023.*-kernel-6.1-x86_64"]
  }
}

resource "aws_instance" "host" {
  ami                    = data.aws_ami.al2023.id
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public.id
  vpc_security_group_ids = [aws_security_group.host.id]
  iam_instance_profile   = aws_iam_instance_profile.host.name

  # Dedicated tenancy removes noisy-neighbour jitter from tail latency. For the headline
  # p99.9 numbers use a .metal instance type, where there is no hypervisor at all.
  tenancy = var.tenancy

  root_block_device {
    volume_size           = var.root_volume_gb
    volume_type           = "gp3"
    iops                  = 6000
    throughput            = 500
    delete_on_termination = true
    encrypted             = true
  }

  metadata_options {
    http_tokens   = "required" # IMDSv2 only
    http_endpoint = "enabled"
  }

  monitoring = true

  # Lets the host stop itself with `shutdown -h now`, which needs no IAM at all. The userdata
  # uses this as the fallback if the ec2:StopInstances API call is unavailable.
  instance_initiated_shutdown_behavior = "stop"

  user_data_replace_on_change = true
  user_data = templatefile("${path.module}/userdata.sh.tftpl", {
    dataset_s3_uri  = var.dataset_s3_uri
    repo_s3_uri     = var.repo_s3_uri
    results_bucket  = aws_s3_bucket.results.bucket
    campaign        = var.campaign
    repeats         = var.repeats
    region          = var.region
    auto_shutdown   = var.auto_shutdown
    max_sessions    = var.max_sessions
    tenancy         = var.tenancy
    paper2_data_s3_prefix = var.paper2_data_s3_prefix
  })

  tags = { Name = local.name }

  # Without these the instance can boot and run its first `aws s3 cp` before the role policy
  # and the S3 endpoint exist: the bootstrap dies on AccessDenied with nothing uploaded.
  # Terraform would otherwise create all of these concurrently -- they are siblings, not parents.
  depends_on = [
    aws_iam_role_policy.s3,
    aws_iam_role_policy.selfstop,
    aws_iam_role_policy_attachment.ssm,
    aws_vpc_endpoint.s3,
    aws_route_table_association.public,
  ]
}
