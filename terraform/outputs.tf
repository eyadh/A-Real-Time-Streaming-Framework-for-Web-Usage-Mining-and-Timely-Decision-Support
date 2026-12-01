output "instance_id" {
  value       = aws_instance.host.id
  description = "Connect with: aws ssm start-session --target <id>"
}

output "results_bucket" {
  value = aws_s3_bucket.results.bucket
}

output "results_prefix" {
  value = "s3://${aws_s3_bucket.results.bucket}/paper1/"
}

output "ssm_command" {
  value = "aws ssm start-session --region ${var.region} --target ${aws_instance.host.id}"
}

output "tail_bootstrap_log" {
  value = "aws ssm start-session --region ${var.region} --target ${aws_instance.host.id} --document-name AWS-StartInteractiveCommand --parameters command='tail -f /var/log/rtbi-bootstrap.log'"
}

output "estimated_on_demand_usd_per_hour" {
  value       = "check current pricing for ${var.instance_type} in ${var.region}; do not hardcode a price in the paper"
  description = "Deliberately not a number: instance pricing changes and a stale figure in a cost table is a correction waiting to happen."
}
